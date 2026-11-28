"""Keep global CFG normalization independent for each packed image."""
import torch


def rescale_cfg_per_sample(conditional, guided, token_counts, minimum=0.0):
    counts=[int(n) for n in token_counts]
    if sum(counts)!=conditional.shape[0] or guided.shape!=conditional.shape or any(n<=0 for n in counts):
        raise ValueError('Invalid packed image token counts for CFG normalization')
    result=[]
    for original,changed in zip(conditional.split(counts),guided.split(counts)):
        scale=(torch.norm(original)/(torch.norm(changed)+1e-8)).clamp(min=minimum,max=1.0)
        result.append(changed*scale)
    return torch.cat(result,dim=0)
