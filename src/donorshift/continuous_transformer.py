"""Experimental continuous-expression token model; trained from scratch."""
import numpy as np
from scipy import sparse

def predict(Xtr,ytr,Xte,seed,epochs=10):
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("Transformer requires pip install -e '.[transformer]'") from exc
    torch.manual_seed(seed);torch.set_num_threads(1)
    Xtr = Xtr.toarray() if sparse.issparse(Xtr) else np.asarray(Xtr)
    Xte = Xte.toarray() if sparse.issparse(Xte) else np.asarray(Xte)
    classes=np.unique(ytr); ys=torch.tensor(np.searchsorted(classes,ytr),dtype=torch.long)
    # Standardize continuous expression using training cells only.
    mean=Xtr.mean(0);sd=Xtr.std(0);sd=np.where(sd>1e-8,sd,1)
    tr=torch.tensor((Xtr-mean)/sd,dtype=torch.float32);te=torch.tensor((Xte-mean)/sd,dtype=torch.float32)
    class Net(nn.Module):
        def __init__(self):
            super().__init__();d=32;g=Xtr.shape[1]
            self.gene=nn.Parameter(torch.randn(g,d)*0.1)
            self.expr=nn.Parameter(torch.randn(g,d)*0.1)
            layer=nn.TransformerEncoderLayer(d_model=d,nhead=4,dim_feedforward=64,dropout=0.,batch_first=True)
            self.encoder=nn.TransformerEncoder(layer,num_layers=1,enable_nested_tensor=False)
            self.head=nn.Linear(d,len(classes))
        def forward(self,x):
            z=self.gene[None,:,:]+x[:,:,None]*self.expr[None,:,:]
            return self.head(self.encoder(z).mean(1))
    net=Net();opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01);lossfn=nn.CrossEntropyLoss()
    net.train()
    for _ in range(epochs):
        for b in torch.randperm(len(tr)).split(64):
            opt.zero_grad(set_to_none=True);loss=lossfn(net(tr[b]),ys[b]);loss.backward();opt.step()
    net.eval()
    with torch.no_grad(): probs=torch.cat([net(b).softmax(-1) for b in te.split(64)]).numpy()
    return classes[probs.argmax(1)],probs.max(1)
