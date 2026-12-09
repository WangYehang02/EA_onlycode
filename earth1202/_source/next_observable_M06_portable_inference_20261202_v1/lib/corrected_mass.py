def corrected(base,residual,torch):
 logits=torch.logit(base.float().clamp(1e-4,1-1e-4));return (base+(torch.sigmoid(logits+residual.float())-torch.sigmoid(logits)).double()).clamp(0,1),logits+residual.float()
