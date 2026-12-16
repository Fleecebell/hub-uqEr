import torch
import torch.nn as nn

import torch.nn.functional as F
import transformers
from transformers import BertConfig,BertModel

class BiEncoderModel(nn.Module):
    def __init__(self, bert_path,pool ="mean",dropout = 0.1,):
        super().__init__()
        config = BertConfig.from_pretrained(bert_path)
        self.bert = BertModel.from_pretrained(bert_path)
        self.pool = pool
        self.dropout = nn.Dropout(p=dropout)

    def encode (self,input_ids,attention_mask,token_type_ids):
        out = self.bert(
            input_ids = input_ids,
            attention_mask = attention_mask,
            token_type_ids = token_type_ids,return_dict = True
        )
        vec = self._pool(out.last_hidden_state,attention_mask=attention_mask)
        vec = self.dropout(vec)
        return F.normalize(vec,p=2,dim=-1)
    def forward(self,batch_a,batch_b):
        embedding_a = self.encode(**batch_a)
        embedding_b = self.encode(**batch_b)

        return embedding_a, embedding_b


    def _pool(self, last_hidden, attention_mask):
        if self.pool == "cls":
            return last_hidden[:, 0, :]

        mask = attention_mask.unsqueeze(-1).float()  # [B, L, 1]

        if self.pool == "mean":
            sum_h = (last_hidden * mask).sum(dim=1)
            count = mask.sum(dim=1).clamp(min=1e-9)
            return sum_h / count

        if self.pool == "max":
            masked = last_hidden + (1 - mask) * (-1e9)
            return masked.max(dim=1).values


class CrossEncoderModel(nn.Module):
    
    def __init__(self, bert_path, dropout=0.1,):
        super().__init__()


        self.bert = BertModel.from_pretrained(bert_path,)

        hidden_size  = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size, 2)

    def forward(self, input_ids, attention_mask, token_type_ids):
        """返回 logits [B, 2]，未经 softmax（CrossEntropyLoss 内部处理）"""
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        cls_vec = out.last_hidden_state[:, 0, :]  # [B, H]
        cls_vec = self.dropout(cls_vec)
        return self.linear(cls_vec)            # [B, 2]




def build_biencoder(bert_path, pool="mean", dropout=0.1,):
    """构建 BiEncoder 并打印参数量。"""
    model = BiEncoderModel(bert_path, pool=pool, dropout=dropout,
                      )
    _print_param_info(model, f"BiEncoder (pool={pool},)")
    return model

def build_crossencoder(bert_path, dropout=0.1,):
    """构建 CrossEncoder 并打印参数量。"""
    model = CrossEncoderModel(bert_path, dropout=dropout,
                         )
    _print_param_info(model, f"CrossEncoder (layers={ 12})")
    return model



def _print_param_info(model, name):
    total = sum(p.numel() for p in model.parameters()) / 1e6
    bert  = sum(p.numel() for p in model.bert.parameters()) / 1e6
    print(f"模型: {name}")
    print(f"参数量: {total:.1f}M  (BERT 骨干: {bert:.1f}M)")
