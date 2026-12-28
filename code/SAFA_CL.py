# -*- coding: UTF-8 -*-
"""SAFA_CL —— SAFA + dropout 双视图对比正则（CL-SAFA，实验性实现）

思路来源：DuoRec (Qiu et al., WSDM 2022) 的 model-level dropout 双视图对比正则。
在 SAFA 的末位置序列表征 his_vector 上加入 InfoNCE：
  - view1 的 prediction 仍用于原 focal 损失（不改主损失）；
  - view1 <-> view2（同一 batch 两次 dropout 前向）互为对比正样本，batch 内其余为负；
  - L = L_focal + cl_weight * L_InfoNCE
只在训练时生效；推理与 SAFA 完全相同（不增加推理开销）。

用法（其余参数同 SAFA）：
  --model_name SAFA_CL --use_cl 1 --cl_weight 0.1 --cl_temp 0.1
未进入 v2 主表；仅用于 Grocery seed0 的预注册小样本试验。
"""
import torch
import torch.nn.functional as F

from models.sequential.SAFA import SAFA


class SAFA_CL(SAFA):
	@staticmethod
	def parse_model_args(parser):
		parser = SAFA.parse_model_args(parser)
		parser.add_argument('--use_cl', type=int, default=1,
							help='1: add dropout-view InfoNCE contrastive loss')
		parser.add_argument('--cl_weight', type=float, default=0.1,
							help='weight of the contrastive loss')
		parser.add_argument('--cl_temp', type=float, default=0.1,
							help='temperature of InfoNCE')
		return parser

	extra_log_args = SAFA.extra_log_args + ['use_cl', 'cl_weight', 'cl_temp']

	def __init__(self, args, corpus):
		super().__init__(args, corpus)
		self.use_cl = int(args.use_cl)
		self.cl_weight = float(args.cl_weight)
		self.cl_temp = float(args.cl_temp)

	def forward(self, feed_dict):
		out1 = super().forward(feed_dict)		# view1：其 prediction 用于 focal
		res = {'prediction': out1['prediction']}
		if self.use_cl and feed_dict.get('phase', '') == 'train':
			out2 = super().forward(feed_dict)	# view2：第二次 dropout 前向
			res['cl_v1'] = out1['his_vector']
			res['cl_v2'] = out2['his_vector']
		return res

	def _cl_loss(self, v1, v2):
		z1 = F.normalize(v1, dim=-1)
		z2 = F.normalize(v2, dim=-1)
		logits = z1 @ z2.t() / self.cl_temp
		labels = torch.arange(z1.size(0), device=z1.device)
		return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))

	def loss(self, out_dict):
		base = super().loss(out_dict)
		if 'cl_v1' in out_dict:
			base = base + self.cl_weight * self._cl_loss(out_dict['cl_v1'], out_dict['cl_v2'])
		return base
