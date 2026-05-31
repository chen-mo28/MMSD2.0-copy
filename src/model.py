from transformers import CLIPModel,BertConfig
from transformers.models.bert.modeling_bert import BertLayer
import torch.nn as nn
import torch
import torch.nn.functional as F
import copy


class GaussianBottleneck(nn.Module):
    def __init__(self, input_dim, latent_dim, output_dim=None, dropout_rate=0.1):
        super(GaussianBottleneck, self).__init__()
        output_dim = output_dim if output_dim is not None else input_dim
        hidden_dim = max(input_dim, latent_dim * 2)

        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.Dropout(dropout_rate),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout_rate),
            nn.GELU()
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.log_var = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, output_dim),
            nn.Dropout(dropout_rate),
            nn.GELU()
        )

    def forward(self, feature):
        hidden = self.encoder(feature)
        mu = self.mu(hidden)
        log_var = self.log_var(hidden).clamp(min=-10.0, max=10.0)
        if self.training:
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            z = mu + std * eps
        else:
            z = mu

        bottleneck_feature = self.decoder(z)
        kl_loss = -0.5 * torch.mean(torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=-1))
        return bottleneck_feature, z, kl_loss


class SupervisedBottleneck(nn.Module):
    def __init__(self, input_dim, latent_dim, label_number, dropout_rate=0.1):
        super(SupervisedBottleneck, self).__init__()
        self.bottleneck = GaussianBottleneck(input_dim, latent_dim, input_dim, dropout_rate)
        self.classifier = nn.Linear(latent_dim, label_number)

    def forward(self, feature):
        bottleneck_feature, z, kl_loss = self.bottleneck(feature)
        logits = self.classifier(z)
        return bottleneck_feature, z, logits, kl_loss


class FuseInformationBottleneck(nn.Module):
    def __init__(self, input_dim, latent_dim, label_number, dropout_rate=0.1, beta=1e-5):
        super(FuseInformationBottleneck, self).__init__()
        hidden_dim = max(input_dim, latent_dim * 2)
        self.beta = beta
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate)
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.log_var = nn.Linear(hidden_dim, latent_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Dropout(dropout_rate),
            nn.Linear(latent_dim, label_number)
        )
        self.loss_fct = nn.CrossEntropyLoss()

    def forward(self, fuse_feature, labels=None):
        hidden = self.encoder(fuse_feature)
        mu = self.mu(hidden)
        log_var = self.log_var(hidden).clamp(min=-8.0, max=8.0)
        if self.training:
            std = torch.exp(0.5 * log_var)
            z = mu + std * torch.randn_like(std)
        else:
            z = mu

        logits = self.classifier(z)
        # Keep this KL scale gentle: average over batch and latent dimensions.
        kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
        ce_loss = None
        loss = None
        if labels is not None:
            ce_loss = self.loss_fct(logits, labels)
            loss = ce_loss + self.beta * kl_loss
        stats = {
            'mib_ce': ce_loss.detach() if ce_loss is not None else None,
            'mib_kl': kl_loss.detach(),
            'mib_loss': loss.detach() if loss is not None else None,
        }
        return logits, loss, stats


class MultimodalInformationBottleneck(nn.Module):
    def __init__(
        self,
        input_dim,
        latent_dim,
        label_number,
        dropout_rate=0.1,
        mode='cmib',
        beta=1e-3,
        aux_weight=0.5
    ):
        super(MultimodalInformationBottleneck, self).__init__()
        mode_alias = {
            'multiview': 'cmib'
        }
        self.mode = mode_alias.get(mode, mode)
        self.beta = beta
        self.aux_weight = aux_weight
        self.loss_fct = nn.CrossEntropyLoss()

        self.text_bottleneck = SupervisedBottleneck(input_dim, latent_dim, label_number, dropout_rate)
        self.image_bottleneck = SupervisedBottleneck(input_dim, latent_dim, label_number, dropout_rate)
        self.interaction_bottleneck = SupervisedBottleneck(input_dim, latent_dim, label_number, dropout_rate)

        self.early_fusion = nn.Sequential(
            nn.LayerNorm(input_dim * 3),
            nn.Linear(input_dim * 3, input_dim),
            nn.Dropout(dropout_rate),
            nn.GELU()
        )
        self.early_bottleneck = SupervisedBottleneck(input_dim, latent_dim, label_number, dropout_rate)

        self.latent_fusion = nn.Sequential(
            nn.LayerNorm(latent_dim * 3),
            nn.Linear(latent_dim * 3, latent_dim),
            nn.Dropout(dropout_rate),
            nn.GELU()
        )
        self.latent_gate = nn.Linear(latent_dim, 1, bias=False)
        self.local_classifier = nn.Linear(latent_dim, label_number)
        self.complete_bottleneck = SupervisedBottleneck(latent_dim, latent_dim, label_number, dropout_rate)

    def fuse_latents(self, text_z, image_z, interaction_z):
        stacked = torch.stack((text_z, image_z, interaction_z), dim=1)
        gate = F.softmax(self.latent_gate(stacked), dim=1)
        gated_fusion = torch.sum(gate * stacked, dim=1)
        concat_fusion = self.latent_fusion(torch.cat((text_z, image_z, interaction_z), dim=-1))
        return gated_fusion + concat_fusion

    def forward(self, text_feature, image_feature, interaction_feature, labels=None):
        if self.mode == 'emib':
            early_feature = self.early_fusion(torch.cat((text_feature, image_feature, interaction_feature), dim=-1))
            _, _, logits, kl_loss = self.early_bottleneck(early_feature)
            loss = None
            if labels is not None:
                loss = self.loss_fct(logits, labels) + self.beta * kl_loss
            return logits, loss, kl_loss

        text_feature, text_z, text_logits, text_kl = self.text_bottleneck(text_feature)
        image_feature, image_z, image_logits, image_kl = self.image_bottleneck(image_feature)
        interaction_feature, interaction_z, interaction_logits, interaction_kl = self.interaction_bottleneck(interaction_feature)
        local_kl = (text_kl + image_kl + interaction_kl) / 3.0
        local_loss = None
        if labels is not None:
            local_loss = (
                self.loss_fct(text_logits, labels)
                + self.loss_fct(image_logits, labels)
                + self.loss_fct(interaction_logits, labels)
            ) / 3.0

        local_fusion = self.fuse_latents(text_z, image_z, interaction_z)
        if self.mode == 'lmib':
            logits = self.local_classifier(local_fusion)
            loss = None
            if labels is not None:
                loss = self.loss_fct(logits, labels) + self.aux_weight * local_loss + self.beta * local_kl
            return logits, loss, local_kl

        if self.mode == 'cmib':
            _, _, logits, complete_kl = self.complete_bottleneck(local_fusion)
            kl_loss = local_kl + complete_kl
            loss = None
            if labels is not None:
                loss = self.loss_fct(logits, labels) + self.aux_weight * local_loss + self.beta * kl_loss
            return logits, loss, kl_loss

        raise ValueError("mib_mode should be one of: none, emib, lmib, cmib")


class MultimodalEncoder(nn.Module):
    def __init__(self, config, layer_number):
        super(MultimodalEncoder, self).__init__()
        layer = BertLayer(config)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(layer_number)])

    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=True):
        all_encoder_layers = []
        all_encoder_attentions = []
        for layer_module in self.layer:
            hidden_states, attention = layer_module(hidden_states, attention_mask, output_attentions=True)
            all_encoder_attentions.append(attention)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers, all_encoder_attentions


class MV_CLIP(nn.Module):
    def __init__(self, args):
        super(MV_CLIP, self).__init__()
        self.model = CLIPModel.from_pretrained("../clip_model")
        self.config = BertConfig.from_pretrained("../bert_model")
        self.config.hidden_size = 512
        self.config.num_attention_heads = 8
        self.trans = MultimodalEncoder(self.config, layer_number=args.layers)
        if args.simple_linear:
            self.text_linear =  nn.Linear(args.text_size, args.text_size)
            self.image_linear =  nn.Linear(args.image_size, args.image_size)
        else:
            self.text_linear =  nn.Sequential(
                nn.Linear(args.text_size, args.text_size),
                nn.Dropout(args.dropout_rate),
                nn.GELU()
            )
            self.image_linear =  nn.Sequential(
                nn.Linear(args.image_size, args.image_size),
                nn.Dropout(args.dropout_rate),
                nn.GELU()
            )

        self.classifier_fuse = nn.Linear(args.text_size , args.label_number)
        self.classifier_text = nn.Linear(args.text_size, args.label_number)
        self.classifier_image = nn.Linear(args.image_size, args.label_number)

        self.loss_fct = nn.CrossEntropyLoss()
        self.att = nn.Linear(args.text_size, 1, bias=False)
        self.mib_mode = getattr(args, 'mib_mode', 'none')
        self.mib_beta = getattr(args, 'mib_beta', 1e-3)
        self.mib_dim = getattr(args, 'mib_dim', 128)
        self.mib_loss_weight = getattr(args, 'mib_loss_weight', 1.0)
        self.mib_aux_weight = getattr(args, 'mib_aux_weight', 0.5)
        self.mib_score_weight = getattr(args, 'mib_score_weight', 0.0)
        self.mib_current_weight = 1.0
        self.mib_stats = {}
        if self.mib_mode == 'fuse':
            self.mib = FuseInformationBottleneck(
                input_dim=args.text_size,
                latent_dim=self.mib_dim,
                label_number=args.label_number,
                dropout_rate=args.dropout_rate,
                beta=self.mib_beta
            )
        elif self.mib_mode != 'none':
            if args.image_size != args.text_size:
                self.image_mib_linear = nn.Sequential(
                    nn.Linear(args.image_size, args.text_size),
                    nn.Dropout(args.dropout_rate),
                    nn.GELU()
                )
            else:
                self.image_mib_linear = nn.Identity()
            self.mib = MultimodalInformationBottleneck(
                input_dim=args.text_size,
                latent_dim=self.mib_dim,
                label_number=args.label_number,
                dropout_rate=args.dropout_rate,
                mode=self.mib_mode,
                beta=self.mib_beta,
                aux_weight=self.mib_aux_weight
            )

    def set_mib_weight(self, weight):
        self.mib_current_weight = float(weight)

    def get_mib_stats(self):
        return self.mib_stats

    def forward(self, inputs, labels):
        output = self.model(**inputs,output_attentions=True)
        text_features = output['text_model_output']['last_hidden_state']
        image_features = output['vision_model_output']['last_hidden_state']
        text_feature = output['text_model_output']['pooler_output']
        image_feature = output['vision_model_output']['pooler_output']
        text_feature = self.text_linear(text_feature)
        image_feature = self.image_linear(image_feature)

        text_embeds = self.model.text_projection(text_features)
        image_embeds = self.model.visual_projection(image_features)
        input_embeds = torch.cat((image_embeds, text_embeds), dim=1)
        attention_mask = torch.cat((torch.ones(text_features.shape[0], 50).to(text_features.device), inputs['attention_mask']), dim=-1)
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        fuse_hiddens, all_attentions = self.trans(input_embeds, extended_attention_mask, output_all_encoded_layers=False)
        fuse_hiddens = fuse_hiddens[-1]
        new_text_features = fuse_hiddens[:, 50:, :]
        new_text_feature = new_text_features[
            torch.arange(new_text_features.shape[0], device=inputs['input_ids'].device), inputs['input_ids'].to(torch.int).argmax(dim=-1)
        ]

        new_image_feature = fuse_hiddens[:, 0, :].squeeze(1)

        text_weight = self.att(new_text_feature)
        image_weight = self.att(new_image_feature)    
        att = nn.functional.softmax(torch.stack((text_weight, image_weight), dim=-1),dim=-1)
        tw, iw = att.split([1,1], dim=-1)
        fuse_feature = tw.squeeze(1) * new_text_feature + iw.squeeze(1) * new_image_feature

        logits_mib = None
        loss_mib = None
        self.mib_stats = {}
        if self.mib_mode != 'none':
            if self.mib_mode == 'fuse':
                logits_mib, loss_mib, mib_stats = self.mib(fuse_feature, labels)
            else:
                mib_image_feature = self.image_mib_linear(image_feature)
                logits_mib, loss_mib, mib_stats = self.mib(text_feature, mib_image_feature, fuse_feature, labels)
            if isinstance(mib_stats, dict):
                self.mib_stats = {
                    key: value for key, value in mib_stats.items() if value is not None
                }
            else:
                self.mib_stats = {'mib_kl': mib_stats.detach()}
                if loss_mib is not None:
                    self.mib_stats['mib_loss'] = loss_mib.detach()
            if loss_mib is not None:
                self.mib_stats['mib_effective_weight'] = torch.tensor(
                    self.mib_current_weight * self.mib_loss_weight,
                    device=loss_mib.device
                )

        logits_fuse = self.classifier_fuse(fuse_feature)
        logits_text = self.classifier_text(text_feature)
        logits_image = self.classifier_image(image_feature)
   
        fuse_score = nn.functional.softmax(logits_fuse, dim=-1)
        text_score = nn.functional.softmax(logits_text, dim=-1)
        image_score = nn.functional.softmax(logits_image, dim=-1)

        score = fuse_score + text_score + image_score
        if logits_mib is not None and self.mib_score_weight != 0.0:
            mib_score = nn.functional.softmax(logits_mib, dim=-1)
            score = score + self.mib_score_weight * mib_score

        outputs = (score,)
        if labels is not None:
            loss_fuse = self.loss_fct(logits_fuse, labels)
            loss_text = self.loss_fct(logits_text, labels)
            loss_image = self.loss_fct(logits_image, labels)
            loss = loss_fuse + loss_text + loss_image
            if loss_mib is not None:
                loss = loss + self.mib_loss_weight * self.mib_current_weight * loss_mib

            outputs = (loss,) + outputs
        return outputs


