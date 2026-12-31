# Based on FiLM. Learn subject embeddings and use them to modulate the EEG features in the neuroheed model.

from datetime import datetime
import numpy as np
from enum import Enum

import wandb

from tqdm import tqdm
from torch import nn
from solver import Solver
import torch


class SubjectEmbeddingType(Enum):
    """
    Enum for subject embedding types.
    """
    VECTOR = 1
    MATRIX = 2
    FILM = 3

class SubjectEncodings(nn.Module):
    """
    Learnable subject embeddings
    """
    
    
    
    def __init__(self, num_subjects: int, d_model: int, embedding_type: SubjectEmbeddingType = SubjectEmbeddingType.VECTOR):
        """Create subject embeddings.

        Args:
            num_subjects (int): number of subjects to choose from
            d_model (int): dimensionality of the subject eeg embeddings
            embedding_type (SubjectEmbeddingType): type of subject embeddings (VECTOR or MATRIX)
        """
        super().__init__()
        self.embedding_type = embedding_type
        self.subject_embeddings = nn.Embedding(num_subjects, d_model, scale_grad_by_freq=True)
        nn.init.xavier_uniform_(self.subject_embeddings.weight)
        
    def set_subject_embeddings(self, subject_embeddings: nn.Embedding):
        """Create subject embeddings.

        Args:
            subject_embeddings (nn.Embedding): pre-trained subject embeddings
        """
        self.subject_embeddings = subject_embeddings

    def forward(self, subject_ids:torch.Tensor, input:torch.Tensor):
        """
        Args:
            subject_ids: Tensor of shape [batch_size] containing subject IDs
            input: Tensor of shape [batch_size, d_model] containing input features
        Returns:
            Tensor of shape [batch_size, d_model] containing subject embeddings
        """
        subject_ids_tensor = subject_ids.to(input.device)
        if self.embedding_type == SubjectEmbeddingType.VECTOR:
            return self.subject_embeddings(subject_ids_tensor) + input
        elif self.embedding_type == SubjectEmbeddingType.MATRIX:
            return torch.matmul(self.subject_embeddings(subject_ids_tensor).unsqueeze(1), input)

class FiLMNetwork(SubjectEncodings):
    def __init__(self, num_subjects:int, d_model:int):
        """
        Args:
            num_subjects (int): number of subjects
            d_model (int): dimension of the model
        """
        super().__init__(num_subjects, d_model)
        self.gamma = nn.Embedding(num_subjects, d_model)
        self.beta = nn.Embedding(num_subjects, d_model)
        nn.init.xavier_uniform_(self.gamma.weight)
        nn.init.xavier_uniform_(self.beta.weight)

    def forward(self, subject_ids:torch.Tensor, input:torch.Tensor):
        """
        Args:
            subject_ids: Tensor of shape [batch_size] containing subject IDs
            input: Tensor of shape [batch_size, d_model] containing input features
        Returns:
            Tensor of shape [batch_size, d_model] containing FiLMed output
        """
        subject_ids_tensor = subject_ids.to(input.device)
        gamma = self.gamma(subject_ids_tensor)
        beta = self.beta(subject_ids_tensor)
        assert gamma.isnan().sum() == 0, f"NaN in gamma: {gamma.shape} Count: {torch.isnan(gamma).sum()}"
        assert beta.isnan().sum() == 0, f"NaN in beta: {beta.shape} Count: {torch.isnan(beta).sum()}"
        mul_prod = torch.mul(gamma,input)
        add_sum = torch.add(mul_prod, beta)
        return add_sum
    
class Phase1Solver(Solver):
    def __init__(self, args, model, optimizer, train_data, validation_data, test_data):
        super().__init__(args, model, optimizer, train_data, validation_data, test_data)
        self.subject_embedding_type = args.subject_embedding_type
        self.model.sep_network.freeze_encoder()
        self.model.sep_network.freeze_separator()
        self.model.sep_network.freeze_decoder()
        self.model.sep_network.freeze_subject_embeddings(False)
        
    def _run_one_epoch(self, data_loader, state="train"):
        total_loss = 0
        self.accu_count = 0
        self.optimizer.zero_grad()
        with torch.autograd.detect_anomaly(check_nan=True):
            for i, (eeg, a_mix, a_tgt, a_unatt, subject_ids) in enumerate(tqdm(data_loader)):
                gaussian_noise = torch.randn_like(a_mix) * 0.25
                est_mask = self.model(gaussian_noise, eeg, subject_ids = subject_ids)
                a_tgt_ratio = torch.nan_to_num(a_tgt / a_mix, nan=0.0, posinf=1.0, neginf=0.0)
                a_unatt_ratio = torch.nan_to_num(a_unatt / a_mix, nan=0.0, posinf=1.0, neginf=0.0)
                a_tgt_dif = torch.clamp(a_tgt_ratio, min=1e-6, max=1.0)
                a_unatt_dif = torch.clamp(a_unatt_ratio, min=1e-6, max=1.0)
                a_tgt_dif = a_tgt_dif.to(self.args.device)
                a_unatt_dif = a_unatt_dif.to(self.args.device)
                a_tgt_dif_mask = self.model.sep_network.encoder(a_tgt_dif)
                a_unatt_dif_mask = self.model.sep_network.encoder(a_unatt_dif)
                # Downsample the masks to match the size of the estimated mask
                a_tgt_dif_mask = self.model.sep_network.separator.layer_norm(a_tgt_dif_mask)
                a_tgt_dif_mask = self.model.sep_network.separator.bottleneck_conv1x1(a_tgt_dif_mask)
                a_unatt_dif_mask = self.model.sep_network.separator.layer_norm(a_unatt_dif_mask)
                a_unatt_dif_mask = self.model.sep_network.separator.bottleneck_conv1x1(a_unatt_dif_mask)
                triplets : torch.Tensor = torch.cat([est_mask, a_tgt_dif_mask, a_unatt_dif_mask], dim=0)
                loss = self.loss(triplets, None)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite triplet loss at batch {i}: loss={loss.item()}")
                wandb.log({"train_loss": loss}, step=self.global_step) if state=='train' and self.args.wandb and (self.args.distributed and self.args.local_rank ==0) or not self.args.distributed else None
                if state == "train":
                    if self.args.accu_grad:
                        self.accu_count += 1
                        loss_scaled = loss/(self.args.effec_batch_size / self.args.batch_size)
                        loss_scaled.backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.clip_grad_norm)
                        if self.accu_count == (self.args.effec_batch_size / self.args.batch_size):
                            if self.args.lr_warmup: self._adjust_lr_warmup()
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                            self.accu_count = 0
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.clip_grad_norm)
                        if self.args.lr_warmup: self._adjust_lr_warmup()
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                    # Save the subject embeddings after each batch
                    try:
                        if (self.args.save_embeddings and (i % 10 == 0  and i > 0)) or i == len(data_loader) - 1:
                            if self.args.subject_embedding_type == "FiLM":
                                subject_embeddings = self.model.sep_network.separator.subject_embeddings.state_dict()
                                torch.save(subject_embeddings, f"{self.args.checkpoint_dir}/subject_embeddings/subject_embeddings_epoch_{self.epoch}_step_{i}.pt")
                            elif self.args.subject_embedding_type == "VECTOR":
                                subject_embeddings = self.model.sep_network.separator.subject_embeddings.state_dict()
                                torch.save(subject_embeddings, f"{self.args.checkpoint_dir}/subject_embeddings/subject_embeddings_epoch_{self.epoch}_step_{i}.pt")
                            elif self.args.subject_embedding_type == "MATRIX":
                                subject_embeddings = self.model.sep_network.separator.subject_embeddings.state_dict()
                                torch.save(subject_embeddings, f"{self.args.checkpoint_dir}/subject_embeddings/subject_embeddings_epoch_{self.epoch}_step_{i}.pt")
                            else:
                                raise ValueError(f"Unknown subject embedding type: {self.args.subject_embedding_type}")
                    except:
                        pass
                total_loss += loss.clone().detach()

        return total_loss / (i+1)
                    
class Phase2Solver(Solver):
    def __init__(self, args, model, optimizer, train_data, validation_data, test_data):
        super().__init__(args, model, optimizer, train_data, validation_data, test_data)
        self.subject_embedding_type = args.subject_embedding_type
        self.model.freeze_encoder()
        self.model.freeze_separator()
        self.model.freeze_decoder()
        
    def _run_one_epoch(self, data_loader, state="train"):
        total_loss = 0
        self.accu_count = 0
        self.optimizer.zero_grad()
        for i, (eeg, a_mix, a_tgt, _, subject_id) in enumerate(tqdm(data_loader)):
            est_mask = self.model(a_mix, eeg, subject_id = int(subject_id))
            a_tgt_dif = torch.clamp(a_tgt / a_mix, min=1e-6, max=1.0)
            a_tgt_dif.to(self.args.device)
            a_tgt_dif_mask = self.model.sep_network.encoder(a_tgt_dif)
            loss = self.loss(est_mask, a_tgt_dif_mask)
            wandb.log({"train_loss": loss}, step=self.global_step) if state=='train' and self.args.wandb and (self.args.distributed and self.args.local_rank ==0) or not self.args.distributed else None
            if state == "train":
                if self.args.accu_grad:
                    self.accu_count += 1
                    loss_scaled = loss/(self.args.effec_batch_size / self.args.batch_size)
                    loss_scaled.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.clip_grad_norm)
                    if self.accu_count == (self.args.effec_batch_size / self.args.batch_size):
                        if self.args.lr_warmup: self._adjust_lr_warmup()
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        self.accu_count = 0
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.clip_grad_norm)
                    if self.args.lr_warmup: self._adjust_lr_warmup()
                    self.optimizer.step()
                    self.optimizer.zero_grad()
            total_loss += loss.clone().detach()

        return total_loss / (i+1)
    
class Phase3Solver(Solver):
    def __init__(self, args, model, optimizer, train_data, validation_data, test_data):
        super().__init__(args, model, optimizer, train_data, validation_data, test_data)
        self.subject_embedding_type = args.subject_embedding_type
        self.model.freeze_subject_embeddings()
        
    def _run_one_epoch(self, data_loader, state="train"):
        total_loss = 0
        self.accu_count = 0
        self.optimizer.zero_grad()
        for i, (eeg, a_mix, a_tgt, _, subject_id) in enumerate(tqdm(data_loader)):
            a_tgt_est = self.model(a_mix, eeg, subject_id = subject_id)
            loss = self.loss(a_tgt_est, a_tgt)
            wandb.log({"train_loss": loss}, step=self.global_step) if state=='train' and self.args.wandb and (self.args.distributed and self.args.local_rank ==0) or not self.args.distributed else None
            if state == "train":
                if self.args.accu_grad:
                    self.accu_count += 1
                    loss_scaled = loss/(self.args.effec_batch_size / self.args.batch_size)
                    loss_scaled.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.clip_grad_norm)
                    if self.accu_count == (self.args.effec_batch_size / self.args.batch_size):
                        if self.args.lr_warmup: self._adjust_lr_warmup()
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        self.accu_count = 0
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.clip_grad_norm)
                    if self.args.lr_warmup: self._adjust_lr_warmup()
                    self.optimizer.step()
                    self.optimizer.zero_grad()
            total_loss += loss.clone().detach()

        return total_loss / (i+1)