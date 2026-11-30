import argparse,json,random,shutil,time
from pathlib import Path
import torch
import torch.nn.functional as F
from dataset.music_data import FIELDS,WEIGHTS,read_jsonl,tokenize,digest,write_json
from train.music_pipeline import load_han,document,usable_fields,choose_pair,combine
from model.query_loss import losses
ROOT=Path(__file__).resolve().parent.parent

def song_vector(row,model,device):
    docs=[]; groups=[]
    for field,items in usable_fields(row).items():
        if field=='comments' and len(items)>8: items=[items[i*len(items)//8] for i in range(8)]
        for ids in items: docs.append(document(ids,torch)); groups.append(field)
    if not docs: raise ValueError('Empty song')
    encoded=F.normalize(model(torch.stack(docs).to(device))[0],dim=1)
    vectors={f:F.normalize(encoded[[i for i,g in enumerate(groups) if g==f]].mean(0),dim=0) for f in FIELDS if f in groups}
    return combine(vectors,WEIGHTS,torch)

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        '--source',
        type=Path,
        default=ROOT/'train/model_data_base'
    )

    ap.add_argument(
        '--output',
        type=Path,
        default=ROOT/'train/model_data_retrained'
    )

    ap.add_argument(
        '--pairs',
        type=Path,
        default=ROOT/'dataset/query_pairs.json'
    )

    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--device', default='auto')

    args = ap.parse_args()    
    if args.output.exists(): 
        raise FileExistsError('Choose a new output directory')
    if args.epochs<1 or args.batch_size<2 or args.lr<=0: raise ValueError('Invalid training parameters')
    _,device,model,manifest=load_han(args.source,args.device)
    data=json.loads(args.pairs.read_text(encoding='utf-8'))
    if data['checkpoint_sha256']!=digest(args.source/'han.pt') or data['fingerprint']!=manifest['fingerprint']: raise ValueError('Pair/source mismatch')
    vocab=json.loads((args.source/'word_to_id.json').read_text())
    pairs=data['pairs']; rows={}; replay={}
    for split in ('train','valid'):
        wanted={s['id'] for p in pairs[split] for s in [p['positive'],*p['negatives']]}
        rows[split]={}; replay[split]=[]
        for i,r in enumerate(read_jsonl(args.source/(split+'.jsonl'))):
            if str(r['music4all_id']) in wanted: rows[split][str(r['music4all_id'])]=r
            pair=choose_pair(r,0,i)
            if pair: replay[split].append(pair[:2])
        if wanted!=set(rows[split]) or not pairs[split] or len(replay[split])<2: raise ValueError('Invalid split or insufficient data')
    if {p['query'] for p in pairs['train']} & {p['query'] for p in pairs['valid']}: raise ValueError('Query overlap')
    shutil.copytree(args.source,args.output,ignore=shutil.ignore_patterns('han.pt','song_vectors.pt','training_report.json','vector_report.json','finetune_report.json'))
    checkpoint=torch.load(args.source/'han.pt',map_location='cpu',weights_only=True)
    emb=model.word_attention.embedding.weight
    other=[p for p in model.parameters() if p.requires_grad and p is not emb]
    groups=[{'params':other,'lr':args.lr}]
    if emb.requires_grad: groups.append({'params':[emb],'lr':args.lr*.1})
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    def run(split,epoch,training):
        model.train(training); rng=random.Random(42+epoch if training else 42); items=list(pairs[split]); totals=[0.]*4; count=0
        if training: rng.shuffle(items)
        for start in range(0,len(items),args.batch_size):
            batch=items[start:start+args.batch_size]; n=len(batch)
            with torch.set_grad_enabled(training):
                qids=[[vocab.get(w,1) for w in tokenize(p['query'])] for p in batch]
                if any(not any(i>1 for i in ids) for ids in qids): raise ValueError('Query has no known tokens')
                q=model(torch.stack([document(ids,torch) for ids in qids]).to(device))[0]
                cache={}
                def vec(s):
                    sid=s['id']
                    if sid not in cache: cache[sid]=song_vector(rows[split][sid],model,device)
                    return cache[sid]
                p=torch.stack([vec(x['positive']) for x in batch]); neg=torch.stack([torch.stack([vec(s) for s in x['negatives']]) for x in batch])
                selected=rng.sample(replay[split],min(max(n,2),len(replay[split])))
                a,b=[model(torch.stack([document(x[j],torch) for x in selected]).to(device))[0] for j in (0,1)]
                loss,parts=losses(q,p,neg,a,b)
                if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
                if training:
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
                for j,value in enumerate((loss,*parts)): totals[j]+=value.item()*n
                count+=n
        return dict(zip(('loss','field_loss','query_loss','hard_loss'),[v/count for v in totals]))
    start=time.perf_counter(); history=[]; best=float('inf'); stale=0
    best_epoch = 0

    for epoch in range(args.epochs + 1):

        train = run('train', epoch, True) if epoch else None
        valid = run('valid', 0, False)

        record = {
            'epoch': epoch,
            'train': train,
            'valid': valid,
            'elapsed_seconds': time.perf_counter() - start
        }

        history.append(record)
        print(record, flush=True)

        current_checkpoint = {
            **checkpoint,
            'model_state_dict': model.state_dict(),
            'epoch': epoch,
            'valid_loss': valid['loss']
        }

        # 기존 5차 모델과 비교하기 위한 Epoch 5 저장
        if epoch == 5:
            torch.save(
                current_checkpoint,
                args.output / 'han_epoch5.pt'
            )

        # 가장 낮은 Validation Loss의 모델 저장
        if valid['loss'] < best:
            best = valid['loss']
            best_epoch = epoch
            stale = 0

            torch.save(
                current_checkpoint,
                args.output / 'han.pt'
            )

        else:
            stale += 1

        write_json(
            args.output / 'finetune_report.json',
            {
                'experiment': 'HAN final',
                'history': history,
                'best_epoch': best_epoch,
                'best_valid_loss': best,
                'source_checkpoint': data['checkpoint_sha256'],
                'train_samples': len(pairs['train']),
                'valid_samples': len(pairs['valid']),
                'lr': args.lr,
                'batch_size': args.batch_size,
                'pseudo_labels': True,
                'elapsed_seconds': time.perf_counter() - start
            }
        )

        # 최소 5 Epoch까지 진행 후 Early Stopping 적용
        if epoch >= 5 and stale >= 2:
            print('Early stopping:', epoch, flush=True)
            break

    print('Best Epoch:', best_epoch)
    print('Best Validation Loss:', best)


if __name__ == '__main__':
    main()
