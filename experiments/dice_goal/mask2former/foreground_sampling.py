"""Training-only Mask2Former matched-foreground loss point sampling."""
import types
import torch
import torch.nn.functional as F
from transformers.models.mask2former.modeling_mask2former import sample_point, sigmoid_cross_entropy_loss, dice_loss


def resample_foreground(points, targets, is_foreground):
    """Keep an unbiased half of sampled points; replace the remainder using the target."""
    points=points.clone()
    count=points.shape[1]; half=count//2; nfg=(count-half)//2
    for i in range(len(targets)):
        if not bool(is_foreground[i]): continue
        mask=targets[i,0]>0.5
        if not mask.any(): continue
        near=F.max_pool2d(mask[None,None].float(),5,1,2)[0,0]>0
        coords=[]
        for region,n in ((mask,nfg),(near,count-half-nfg)):
            xy=region.nonzero()
            chosen=xy[torch.randint(len(xy),(n,),device=xy.device)]
            y,x=chosen.unbind(1)
            coords.append(torch.stack(((x.float()+.5)/mask.shape[1],(y.float()+.5)/mask.shape[0]),1))
        replace=torch.randperm(count,device=points.device)[:count-half]
        points[i,replace]=torch.cat(coords)
    return points


def install(criterion):
    def loss_masks(self,masks_queries_logits,mask_labels,indices,num_masks):
        pred=masks_queries_logits[self._get_predictions_permutation_indices(indices)][:,None]
        targets,_=self._pad_images_to_max_in_batch(mask_labels)
        targets=targets[self._get_targets_permutation_indices(indices)][:,None]
        matched=torch.cat([labels[tgt] for labels,(_,tgt) in zip(self.sampling_class_labels,indices)])
        with torch.no_grad():
            coords=self.sample_points_using_uncertainty(pred,lambda logits:self.calculate_uncertainty(logits),self.num_points,self.oversample_ratio,self.importance_sample_ratio)
            coords=resample_foreground(coords,targets,matched==1)
            labels=sample_point(targets,coords,align_corners=False).squeeze(1)
        logits=sample_point(pred,coords,align_corners=False).squeeze(1)
        return {'loss_mask':sigmoid_cross_entropy_loss(logits,labels,num_masks),'loss_dice':dice_loss(logits,labels,num_masks)}
    criterion.loss_masks=types.MethodType(loss_masks,criterion)
