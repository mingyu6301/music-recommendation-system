import torch
import torch.nn.functional as F

def losses(q,p,n,a,b):
    q,p,n,a,b = [F.normalize(x,dim=-1) for x in (q,p,n,a,b)]
    pos=(q*p).sum(-1)
    neg=torch.einsum('bd,bkd->bk',q,n)
    query=F.cross_entropy(torch.cat([pos[:,None],neg],1)/.07,torch.zeros(len(q),dtype=torch.long,device=q.device))
    hard=F.relu(.2+neg-pos[:,None]).mean()
    logits=a@b.T/.07
    labels=torch.arange(len(a),device=q.device)
    field=(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))/2
    return .3*field+.5*query+.2*hard, (field,query,hard)
