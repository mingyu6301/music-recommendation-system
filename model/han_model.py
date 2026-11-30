
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence
)


# =========================================
# 1. Word-level Attention
# =========================================

class WordAttention(nn.Module):

    def __init__(
        self,
        embedding_matrix,
        hidden_size=64,
        attention_size=64,
        trainable_embedding=False
    ):
        super().__init__()

        vocab_size, embedding_dim = embedding_matrix.shape

        self.embedding = nn.Embedding.from_pretrained(
            embedding_matrix,
            freeze=not trainable_embedding,
            padding_idx=0
        )

        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )

        self.attention = nn.Linear(
            hidden_size * 2,
            attention_size
        )

        self.context_vector = nn.Linear(
            attention_size,
            1,
            bias=False
        )

    def forward(self, word_ids):

        # (batch, words)
        mask = word_ids != 0
        lengths = mask.sum(dim=1)

        # 빈 문장도 GRU 실행이 가능하도록 처리
        safe_lengths = lengths.clamp(min=1)

        embedded = self.embedding(word_ids)

        packed = pack_padded_sequence(
            embedded,
            safe_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_output, _ = self.gru(packed)

        gru_output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=word_ids.size(1)
        )

        attention_hidden = torch.tanh(
            self.attention(gru_output)
        )

        scores = self.context_vector(
            attention_hidden
        ).squeeze(-1)

        scores = scores.masked_fill(
            ~mask,
            -1e9
        )

        weights = F.softmax(scores, dim=1)

        weights = weights * mask.float()

        weights = weights / weights.sum(
            dim=1,
            keepdim=True
        ).clamp(min=1e-9)

        sentence_vector = torch.sum(
            gru_output * weights.unsqueeze(-1),
            dim=1
        )

        return sentence_vector, weights


# =========================================
# 2. Sentence-level Attention
# =========================================

class SentenceAttention(nn.Module):

    def __init__(
        self,
        input_size=128,
        hidden_size=64,
        attention_size=64
    ):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )

        self.attention = nn.Linear(
            hidden_size * 2,
            attention_size
        )

        self.context_vector = nn.Linear(
            attention_size,
            1,
            bias=False
        )

    def forward(self, sentence_vectors, sentence_mask):

        lengths = sentence_mask.sum(dim=1)
        safe_lengths = lengths.clamp(min=1)

        packed = pack_padded_sequence(
            sentence_vectors,
            safe_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_output, _ = self.gru(packed)

        gru_output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=sentence_vectors.size(1)
        )

        attention_hidden = torch.tanh(
            self.attention(gru_output)
        )

        scores = self.context_vector(
            attention_hidden
        ).squeeze(-1)

        scores = scores.masked_fill(
            ~sentence_mask,
            -1e9
        )

        weights = F.softmax(scores, dim=1)

        weights = weights * sentence_mask.float()

        weights = weights / weights.sum(
            dim=1,
            keepdim=True
        ).clamp(min=1e-9)

        document_vector = torch.sum(
            gru_output * weights.unsqueeze(-1),
            dim=1
        )

        return document_vector, weights


# =========================================
# 3. 전체 HAN 인코더
# =========================================

class HANEncoder(nn.Module):

    def __init__(self, embedding_matrix, trainable_embedding=False):
        super().__init__()

        self.word_attention = WordAttention(
            embedding_matrix=embedding_matrix,
            trainable_embedding=trainable_embedding
        )

        self.sentence_attention = SentenceAttention()

    def forward(self, documents):

        # documents: (batch, sentences, words)

        batch_size, num_sentences, num_words = documents.shape

        # 문장 단위로 펼치기
        flat_words = documents.reshape(
            batch_size * num_sentences,
            num_words
        )

        # Word-level Attention
        sentence_vectors, word_weights = (
            self.word_attention(flat_words)
        )

        # 문장 벡터 복원
        sentence_vectors = sentence_vectors.reshape(
            batch_size,
            num_sentences,
            -1
        )

        word_weights = word_weights.reshape(
            batch_size,
            num_sentences,
            num_words
        )

        # 유효한 문장 확인
        sentence_mask = documents.ne(0).any(dim=2)

        # Sentence-level Attention
        document_vectors, sentence_weights = (
            self.sentence_attention(
                sentence_vectors,
                sentence_mask
            )
        )

        return (
            document_vectors,
            word_weights,
            sentence_weights
        )


# =========================================
# 4. 실행 테스트
# =========================================

if __name__ == "__main__":

    embedding_matrix = torch.load(
        __import__("pathlib").Path(__file__).resolve().parent.parent / "train/model_data_final/embeddings.pt",
        map_location="cpu",
        weights_only=True
    )

    model = HANEncoder(embedding_matrix)
    model.eval()

    # 문서 2개
    # 각 문서 최대 3문장
    # 각 문장 최대 6단어
    sample = torch.tensor([
        [
            [2, 3, 4, 5, 0, 0],
            [6, 7, 8, 0, 0, 0],
            [9, 10, 11, 12, 0, 0]
        ],
        [
            [13, 14, 15, 0, 0, 0],
            [16, 17, 18, 19, 0, 0],
            [0, 0, 0, 0, 0, 0]
        ]
    ])

    with torch.no_grad():
        doc_vectors, word_weights, sentence_weights = model(sample)

    print("===== HAN 전체 구조 테스트 =====")
    print("입력 크기:", sample.shape)
    print("문서 벡터 크기:", doc_vectors.shape)
    print("단어 Attention 크기:", word_weights.shape)
    print("문장 Attention 크기:", sentence_weights.shape)
    print("문장 Attention 합:", sentence_weights.sum(dim=1))
    print("NaN 발생:", torch.isnan(doc_vectors).any().item())
    print("===== 테스트 완료 =====")
