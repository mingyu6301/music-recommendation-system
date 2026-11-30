import argparse,json,random
from pathlib import Path
import numpy as np
from dataset.music_data import read_jsonl,write_json,digest,clean_text
from train.music_pipeline import search
from evaluation.semantic_auto import find_dataset,read_selected_songs

ROOT=Path(__file__).resolve().parent.parent
SOURCE=ROOT/'train/model_data_base'
# Distinct intent groups, not paraphrases of the evaluation queries.
TRAIN=[
'accepting personal mistakes','gratitude toward a parent','childhood memories','fear of growing old','anger at injustice','regret over missed opportunities','finding personal identity','freedom from social expectations','missing a hometown','celebrating friendship','forgiving someone who betrayed you','struggling with addiction','questioning religious faith','the passing of time','appreciating ordinary life','the excitement of travel','protecting the natural world','feeling misunderstood by family','the burden of guilt','reuniting with an old friend','the pressure to succeed','jealousy in a relationship','learning to trust again','the fear of commitment','accepting mortality','escaping a controlling relationship','the joy of dancing','protesting war','the beauty of nature','homesickness while traveling','the pain of unrequited love','taking responsibility for your actions']
VALID=['making peace with aging','admiration for a mentor','the loss of innocence','frustration with materialism','finding belonging in a community','the uncertainty of adulthood','the value of honesty','rebuilding trust in a friendship']

def chunks(value,limit=12):
    values=value if isinstance(value,list) else [value]
    result=[]
    for v in values:
        words=clean_text(v).split()
        result.extend(' '.join(words[i:i+100]) for i in range(0,len(words),75) if len(words[i:i+100])>=5)
    if len(result)>limit:
        result=[result[i*len(result)//limit] for i in range(limit)]
    return result

def main():
    from sentence_transformers import SentenceTransformer
    ap=argparse.ArgumentParser(); ap.add_argument('--source',type=Path,default=SOURCE); ap.add_argument('--output',type=Path,default=ROOT/'dataset/query_pairs_generated.json'); ap.add_argument('--candidates', type=int, default=150); ap.add_argument('--positives',type=int,default=4); ap.add_argument('--negatives',type=int,default=3); ap.add_argument('--device',default='auto'); args=ap.parse_args()
    if min(args.candidates,args.positives,args.negatives)<1: raise ValueError('Positive counts required')
    pools=[]; wanted=set()
    for split,topics in [('train',TRAIN),('valid',VALID)]:
        ids={str(r['music4all_id']) for r in read_jsonl(args.source/(split+'.jsonl'))}
        for topic in topics:
            q='A song about '+topic
            found=search(args.source,q,1000000,args.device)['results']
            candidates=[(str(r['music4all_id']),float(r['score'])) for r in found if str(r['music4all_id']) in ids][:args.candidates]
            pools.append((split,q,candidates)); wanted.update(s for s,_ in candidates)
            print(split,q,len(candidates),flush=True)
    songs=read_selected_songs(find_dataset(ROOT/'dataset'),wanted)
    teacher=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    texts=[]; ranges={}
    for sid,song in songs.items():
        l=chunks(song.get('lyrics')); c=chunks(song.get('comments') or song.get('comment'))
        if not l and not c: continue
        start=len(texts); texts.extend(l+c); ranges[sid]=(start,start+len(l),len(texts))
    if not texts: raise ValueError('No teacher texts')
    vectors=teacher.encode(texts,batch_size=32,normalize_embeddings=True,show_progress_bar=True)
    qs=teacher.encode([q for _,q,_ in pools],normalize_embeddings=True)
    pairs={'train':[],'valid':[]}; skipped=[]
    for (split,q,candidates),v in zip(pools,qs):
        scores=[]
        for sid,han in candidates:
            if sid not in ranges: continue
            a,b,c=ranges[sid]; l=float((vectors[a:b]@v).max()) if b>a else None; r=float((vectors[b:c]@v).max()) if c>b else None
            score=.75*l+.25*r if l is not None and r is not None else l if l is not None else r
            scores.append({'id':sid,'teacher':score,'han':han})
        positives=sorted((s for s in scores if s['teacher']>=.36),key=lambda s:-s['teacher'])[:args.positives]
        count=0
        for p in positives:
            negatives=sorted((s for s in scores if s['id']!=p['id'] and s['teacher']<.24 and p['teacher']-s['teacher']>=.15),key=lambda s:-s['han'])[:args.negatives]
            if len(negatives)!=args.negatives: continue
            pairs[split].append({'query':q,'positive':p,'negatives':negatives}); count+=1
        if not count: skipped.append(q)
    write_json(args.output,{'checkpoint_sha256':digest(args.source/'han.pt'),'fingerprint':json.loads((args.source/'manifest.json').read_text())['fingerprint'],'teacher':'all-MiniLM-L6-v2','pairs':pairs,'skipped':skipped})
    print({k:len(v) for k,v in pairs.items()},'skipped:',len(skipped),flush=True)
    if not all(pairs.values()): raise RuntimeError('Insufficient pseudo labels; inspect output before adjusting thresholds')

TRAIN += [
    # 가족과 인간관계 (16개)
    "the bond between siblings",
    "raising a child",
    "the sacrifices made by a mother",
    "the absence of a father",
    "protecting someone you care about",
    "growing apart from childhood friends",
    "the importance of loyalty",
    "being separated from family",
    "reconciliation after a family argument",
    "the warmth of family gatherings",
    "feeling invisible in a relationship",
    "the responsibilities of parenthood",
    "keeping a promise to someone",
    "the consequences of betrayal",
    "respecting another person's boundaries",
    "supporting a friend through illness",

    # 자아와 성장 (16개)
    "discovering your own strengths",
    "accepting personal imperfections",
    "letting go of perfectionism",
    "learning from criticism",
    "the struggle for independence",
    "overcoming personal pride",
    "being true to yourself",
    "finding purpose through work",
    "accepting responsibility for failure",
    "breaking destructive habits",
    "developing patience",
    "learning to appreciate yourself",
    "the conflict between dreams and duty",
    "changing your perspective on life",
    "finding meaning in simple experiences",
    "standing up for personal beliefs",

    # 사랑과 관계 (16개)
    "secret admiration for someone",
    "the uncertainty of falling in love",
    "love across a great distance",
    "the beauty of lasting commitment",
    "the excitement of a first kiss",
    "waiting for someone to return",
    "the difficulty of expressing affection",
    "love that cannot be openly expressed",
    "the fear of losing a partner",
    "growing old together",
    "the innocence of first love",
    "choosing between love and freedom",
    "the pain of emotional neglect",
    "the consequences of dishonesty in love",
    "the importance of mutual understanding",
    "rediscovering affection in a marriage",

    # 기억과 시간 (16개)
    "remembering a childhood home",
    "the nostalgia of old photographs",
    "memories of summer holidays",
    "the disappearance of familiar places",
    "remembering someone from the past",
    "the end of a school year",
    "watching the seasons change",
    "the fleeting nature of youth",
    "remembering a special birthday",
    "the passage from childhood to adulthood",
    "memories connected to a familiar smell",
    "returning to a forgotten place",
    "the feeling of time moving too quickly",
    "remembering a childhood dream",
    "preserving memories of loved ones",
    "the meaning of a final farewell",

    # 사회와 현실 (16개)
    "the struggle against discrimination",
    "the consequences of greed",
    "the difficulties of poverty",
    "the desire for equality",
    "the impact of political corruption",
    "resisting social conformity",
    "the consequences of violence",
    "the experiences of displaced people",
    "the exploitation of workers",
    "the dangers of prejudice",
    "the pressure of modern society",
    "the pursuit of social justice",
    "the value of human dignity",
    "the consequences of environmental destruction",
    "the desire for world peace",
    "the conflict between wealth and morality",

    # 삶과 철학 (16개)
    "the meaning of existence",
    "the search for spiritual truth",
    "the uncertainty of destiny",
    "the relationship between choice and fate",
    "the importance of compassion",
    "the consequences of selfishness",
    "the meaning of personal sacrifice",
    "the mystery of the universe",
    "the value of forgiveness",
    "the conflict between reason and emotion",
    "the acceptance of change",
    "the temporary nature of material possessions",
    "the beauty of human kindness",
    "the meaning of true freedom",
    "the relationship between life and death",
    "the importance of living in the present",

    # 자연과 공간 (16개)
    "walking through a quiet forest",
    "watching the ocean at sunset",
    "the atmosphere of a rainy afternoon",
    "the arrival of spring",
    "the silence of a snowy landscape",
    "the beauty of mountain scenery",
    "the power of a thunderstorm",
    "traveling along an empty road",
    "the atmosphere of a crowded city",
    "watching stars in the sky",
    "the feeling of being near a river",
    "the warmth of summer sunshine",
    "the atmosphere of autumn leaves",
    "the vastness of the desert",
    "the peacefulness of rural life",
    "the sound of rain against a window",

    # 복합 감정 및 상황 (16개)
    "feeling proud yet ashamed of your past",
    "feeling excited and nervous before a journey",
    "loving someone while fearing commitment",
    "feeling grateful despite personal hardship",
    "remembering childhood with joy and regret",
    "feeling angry about injustice but choosing peace",
    "feeling relieved after admitting a mistake",
    "missing home while enjoying independence",
    "feeling afraid yet curious about the unknown",
    "feeling guilty while seeking forgiveness",
    "celebrating success while remembering sacrifices",
    "feeling disappointed but remaining patient",
    "loving your family while seeking independence",
    "feeling nostalgic while accepting change",
    "feeling frustrated by society while valuing kindness",
    "feeling uncertain while following personal beliefs"
]

VALID += [
    # 가족과 인간관계
    "the relationship between grandparents and grandchildren",
    "the difficulty of asking for help",
    "the emotional cost of keeping secrets",
    "welcoming a new member into a family",

    # 자아와 성장
    "accepting constructive advice",
    "discovering an unexpected talent",
    "learning to set personal boundaries",
    "finding satisfaction without competition",

    # 사랑과 관계
    "the emotional distance between married partners",
    "expressing affection through small gestures",
    "the tension between romance and responsibility",
    "the anticipation of a romantic meeting",

    # 기억과 시간
    "remembering the final day of school",
    "the memories associated with an old song",
    "watching a familiar neighborhood change",
    "the emotional meaning of inherited objects",

    # 사회와 현실
    "the isolation caused by technology",
    "the dignity of ordinary workers",
    "the conflict between tradition and progress",
    "the importance of helping strangers",

    # 삶과 철학
    "the limits of human knowledge",
    "the meaning of keeping one's word",
    "the relationship between happiness and possessions",
    "accepting that some questions have no answers",

    # 자연과 공간
    "watching the sunrise over a city",
    "the atmosphere of a distant island",
    "the changing colors of the evening sky",
    "the experience of sailing across the sea",

    # 복합 감정 및 상황
    "feeling grateful and regretful about a past decision",
    "feeling curious but cautious around strangers",
    "feeling proud of someone while missing their presence",
    "feeling relieved yet uncertain after leaving a job"
]

assert len(TRAIN) == 160
assert len(VALID) == 40
assert len(set(TRAIN + VALID)) == 200

if __name__ == '__main__':
    print(f"TRAIN 검색어: {len(TRAIN)}개")
    print(f"VALID 검색어: {len(VALID)}개")
    print(f"전체 검색어: {len(TRAIN) + len(VALID)}개")

    main()
