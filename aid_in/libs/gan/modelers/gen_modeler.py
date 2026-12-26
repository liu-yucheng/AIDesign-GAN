"""Generator modeler.

Contains elements based on [1], [2], and [3].
Contains elements added by liu-yucheng.

NOTE: The [*] reference list is in AIDesign-In-Modeling GAN's main README.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

from os import path as ospath

import torch
from torch import nn

from aid_in.libs.gan import accelerations, structs
from aid_in.libs.gan.modelers import _helpers, modeler

# Aliases

_find_fairness_factors = _helpers.find_fairness_factors
_find_batch_means = _helpers.find_batch_means
_GenStruct = structs.GenStruct
_join = ospath.join
_logit = torch.logit
_inference_mode = torch.inference_mode
_Modeler = modeler.Modeler
_Module = nn.Module
_paral_model = _helpers.paral_model
_prep_batch_and_labels = _helpers.prep_batch_and_labels
_Tensor = torch.Tensor
_torch_randn = torch.randn

# End


class GenModeler(_Modeler):
    """Generator modeler."""

    pretrained_source_section_name = "generator"
    """Modelers configuration section name of a source pre-trained model."""
    pretrained_fallback_state_name = "model_saves/generator_state_curr.pt.zip"
    """Fallback state file name relative to a source pre-trained model folder."""

    def __init__(
        self,
        model_path,
        config,
        device,
        gpu_count,
        train=True,
        aggressive_acceleration=accelerations.DEFAULT_AGGRESSIVE_ACCELERATION,
    ):
        """Initialize the instance with the given arguments.

        Args:
            model_path: a model path
            config: a modelers config
            device: Device to use.
                Will be the GPUs if they are available.
            gpu_count: Number of GPUs to use.
                0 means no GPU available.
                >= 1 means some GPUs available.
            train: Training mode flag.
                Controls whether to setup the optimizer.
            aggressive_acceleration: an optional aggressive acceleration switch
        """
        super().__init__(
            model_path,
            config,
            device,
            gpu_count,
            aggressive_acceleration=aggressive_acceleration,
        )

        # Setup self.model

        struct_loc = _join(self.model_path, self.config["struct_name"])
        struct_def = _GenStruct.load(struct_loc)
        exec(struct_def)
        self.model = self.model.to(self.device)
        self.model = _paral_model(self.model, self.device, self.gpu_count)

        self.input_shape = [
            1,
            int(self.config["noise_channel_count"]),
            int(self.config["noise_resolution"]),
            int(self.config["noise_resolution"]),
        ]

        self.output_shape = [
            1,
            int(self.config["image_channel_count"]),
            int(self.config["image_resolution"]),
            int(self.config["image_resolution"]),
        ]

        # End

        self._init_after_model_setup(train)

    def gen_noises(self, count):
        """Generates a random set of input noises for the model.

        Args:
            count: Number of input noises.
                Definitely on the CPUs.

        Returns:
            noises: The generated set of noises.
                Definitely on the CPUs.
        """
        count = int(count)

        zr = self.config["noise_resolution"]
        zc = self.config["noise_channel_count"]

        noises = _torch_randn(count, zc, zr, zr)
        return noises

    def train(self, d_model, noises, label):
        """Trains the model with the given args.

        Set self.model to training mode.
        Set d_model to training mode.
        Generate a training batch with the given noises.
        Forward pass the batch to the discriminator model.
        Find the loss.
        Backward the loss to find the gradients.
        Return the average output and the loss value.
        NOTE: The caller of this function needs to manually call the clear_grads and step_optim functions of self to
            ensure the functioning of the training algorithm.

        Args:
            d_model: A discriminator model.
                Can be on either the CPUs or the GPUs.
                Preferred to be on the GPUs.
                This function will not change the device of d_model.
            noises: Some noises used to generate the training batch.
                Can be on either the CPUs or GPUs.
                Preferred to be on the CPUs.
            label: A target label.
                Definitely on the CPUs.

        Returns:
            out_mean: Mean(D(G(noises))).
                The average output of d_model.
                Definitely on the CPUs.
            loss_val: Loss(D(G(noises)), label).
                The loss of the model.
                Definitely on the CPUs.

        Raises:
            ValueError: if self.optim is None
        """
        if self.optim is None:
            raise ValueError("self.optim cannot be None")

        d_model: _Module = d_model
        noises: _Tensor = noises

        model_training = self.model.training
        d_model_training = d_model.training
        self.model.train(True)
        d_model.train(True)

        with self.activation_offloading():
            with self.autocast():
                noises = noises.to(self.device, non_blocking=self.non_blocking)
                batch = self.model(noises)
                batch: _Tensor = batch.float()

                batch, labels = _prep_batch_and_labels(batch, label, self.device, self.non_blocking)
                output = d_model(batch)
                output = _find_batch_means(output)
                output: _Tensor = output.view(-1)
            # end with

            output = output.float()
            loss: _Tensor = self.bce_loss(output, labels)
            loss.backward()
        # end with

        self.model.train(model_training)
        d_model.train(d_model_training)

        out_mean = output.mean().item()
        loss_val = loss.item()
        return out_mean, loss_val

    def train_and_step(self, d_model, noises, label):
        """Trains and steps the model with the given args.

        Set self.model to training mode.
        Set d_model to training mode.
        Clear the model gradients.
        Generate a training batch with the given noises.
        Forward pass the batch to the discriminator model.
        Find the loss.
        Find the gradients with a backward pass.
        Optimize/Update the model.
        Return the average output and the loss value.

        Args:
            d_model: A discriminator model.
                Can be on either the CPUs or the GPUs.
                Preferred to be on the GPUs.
                This function will not change the device of d_model.
            noises: Some noises used to generate the training batch.
                Can be on either the CPUs or GPUs.
                Preferred to be on the CPUs.
            label: A target label.
                Definitely on the CPUs.

        Returns:
            out_mean: Mean( D(G(noises)) ).
                The average output of d_model.
                Definitely on the CPUs.
            loss_val: Loss(D(G(noises)), label).
                The loss of the model.
                Definitely on the CPUs.

        Raises:
            ValueError: if self.optim is None
        """
        if self.optim is None:
            raise ValueError("self.optim cannot be None")

        d_model: _Module = d_model
        noises: _Tensor = noises

        model_training = self.model.training
        d_model_training = d_model.training
        self.model.train(True)
        d_model.train(True)

        self.model.zero_grad()
        self.optim.zero_grad()

        with self.activation_offloading():
            with self.autocast():
                noises = noises.to(self.device, non_blocking=self.non_blocking)
                batch = self.model(noises)
                batch: _Tensor = batch.float()

                batch, labels = _prep_batch_and_labels(batch, label, self.device, self.non_blocking)
                output = d_model(batch)
                output = _find_batch_means(output)
                output: _Tensor = output.view(-1)
            # end with

            output = output.float()
            loss: _Tensor = self.bce_loss(output, labels)
            loss.backward()
        # end with
        self.optim.step()

        self.model.train(model_training)
        d_model.train(d_model_training)

        out_mean = output.mean().item()
        loss_val = loss.item()
        return out_mean, loss_val

    def _find_fair_losses(self, real_labels, fake_labels, dxs2, dgzs2):
        """Finds the fairness losses.

        For use in the train_fair and valid_fair methods.

        Args:
            real_labels: a batch of real labels
            fake_labels: a batch of fake labels
            dxs2: a batch of D(X) results
            dgzs2: a batch of D(G(Z)) results

        Returns:
            results: A tuple that contains the following items.
            (lgr, lgf, lgcr, lgcf, lg): The results items.
                Appears as defined in the docstrings of train_fair and valid_fair methods.
        """
        real_labels: _Tensor = real_labels
        fake_labels: _Tensor = fake_labels
        dxs2: _Tensor = dxs2
        dgzs2: _Tensor = dgzs2

        # Find the classic losses on real and fake
        lgr: _Tensor = self.bce_loss(dxs2, real_labels)
        lgf: _Tensor = self.bce_loss(dgzs2, fake_labels)
        # -

        # Find dx_factor, dgz_factor,
        #   cluster_dx_factor, cluster_dgz_factor,
        #   cluster_dx_overact_slope, cluster_dgz_overact_slope

        if self.has_fairness:
            config = self.config["fairness"]
            fair_facs = _find_fairness_factors(config)
        else:  # elif not self.has_fairness
            fair_facs = _find_fairness_factors()
        # end if

        (
            dx_fac,
            dgz_fac,
            clust_dx_fac,
            clust_dgz_fac,
            clust_dx_oa_slope,
            clust_dgz_oa_slope,
        ) = fair_facs

        # End

        logit_reals = _logit(real_labels, eps=self.eps)
        logit_fakes = _logit(fake_labels, eps=self.eps)
        logit_dxs2 = _logit(dxs2, eps=self.eps)
        logit_dgzs2 = _logit(dgzs2, eps=self.eps)

        sl_reals: _Tensor = self.softsign(logit_reals)
        sl_fakes: _Tensor = self.softsign(logit_fakes)
        sl_dxs2: _Tensor = self.softsign(logit_dxs2)
        sl_dgzs2: _Tensor = self.softsign(logit_dgzs2)

        clust_dx_diffs2 = sl_dxs2.sub(sl_reals)
        clust_dgz_diffs2 = sl_fakes.sub(sl_dgzs2)
        clust_dx_diff2 = clust_dx_diffs2.mean()
        clust_dgz_diff2 = clust_dgz_diffs2.mean()

        # Handle overacting

        real = real_labels.mean().item()
        fake = fake_labels.mean().item()
        dx2 = dxs2.mean().item()
        dgz2 = dgzs2.mean().item()

        if dx2 <= real:
            clust_dx_slope = clust_dx_oa_slope
        else:
            clust_dx_slope = self.wmm_factor
        # end if

        if dgz2 >= fake:
            clust_dgz_slope = clust_dgz_oa_slope
        else:
            clust_dgz_slope = self.wmm_factor
        # end if

        # End
        # Find the cluster losses on real and fake

        lgcr = 50 + 25 * clust_dx_slope * clust_dx_diff2
        lgcf = 50 + 25 * clust_dgz_slope * clust_dgz_diff2
        lgcr.clamp_(0, 100)
        lgcf.clamp_(0, 100)

        # End

        # Find the weighted sum of losses
        lg: _Tensor = dx_fac * lgr + dgz_fac * lgf + clust_dx_fac * lgcr + clust_dgz_fac * lgcf

        lg.clamp_(0, 100)

        results = (lgr, lgf, lgcr, lgcf, lg)

        return results

    def train_fair(self, d_model, real_data, real_label, fake_noises, fake_label):
        """Fairly trains the model with the given args.

        For use in the Fair Predictive Alternating SGD algorithm by liu-yucheng.
        Set self.model to training mode.
        Set d_model to training mode.
        For the real batch:
            Forward pass the batch to d_model.
            Find the loss on real.
        For the fake batch:
            Forward pass the noises to self.model to get a fake batch.
            Forward pass the fake batch to d_model.
            Find the loss on fake.
        After finding the 2 losses, find the cluster loss.
        Find the total loss.
        Backward the total loss to find the gradients.
        Return the results.
        NOTE: The caller of this function needs to manually call the clear_grads and step_optim functions of self to
            ensure the functioning of the training algorithm.

        Args:
            d_model: A discriminator model.
                Can be on either the CPUs or the GPUs.
                Preferred to be on the GPUs.
                This function will not change the device of d_model.
            real_data: A batch of real data.
                Can be on either the CPUs or GPUs.
                Preferred to be on the CPUs.
            real_label: A real target label wrt. G.
                Usually be close to 0.
                Definitely on the CPUs.
            fake_noises: Some fake noises.
                Can be on either the CPUs or GPUs.
                Preferred to be on the CPUs.
            fake_label: A fake target label wrt. G.
                Usually be close to 1.
                Definitely on the CPUs.

        Returns:
            results: A tuple that contains the following items.
            dx_item2, : Mean(D(X)).
                The mean output of D on the real batch.
                Definitely on the CPUs.
            dgz_item2, : Mean( D(G(Z)) ).
                The mean output of D on the fake batch.
                Definitely on the CPUs.
            lgr_item, : Loss(G, X).
                The classic loss of G on the real batch.
                Definitely on the CPUs.
            lgf_item, : Loss(G, G(Z)).
                The classic loss of G on the fake batch.
                Definitely on the CPUs.
            lgcr_item, : Loss(G, Cluster, X).
                The cluster loss of G on the real batch.
                = 50 + 25 * (
                    softsign(wmm_factor * Mean( logit(dxs2) )) - softsign(wmm_factor * Mean( logit(real_labels) ))
                ).
                Softsigned Wasserstein 1 metric mean based on module note reference [3].
                Clamped to range [0, 100].
                Definitely on the CPUs.
            lgcf_item, : Loss(G, Cluster, G(Z)).
                The cluster loss of G on the fake batch.
                = 50 + 25 * (
                    softsign(wmm_factor * Mean( logit(fake_labels) )) - softsign(wmm_factor * Mean( logit(dgzs2) ))
                ).
                Softsigned Wasserstein 1 metric mean based on module note reference [3].
                Clamped to range [0, 100].
                Definitely on the CPUs.
            lg_item: Loss(G).
                = dx_factor * lgr + dgz_factor * lgf + cluster_dx_factor * lgcr + cluster_dgz_factor * lgcf.
                Clamped to range [0, 100].
                Definitely on the CPUs.

        Raises:
            ValueError: if self.optim is None
        """
        if self.optim is None:
            raise ValueError("self.optim cannot be None")

        d_model: _Module = d_model
        fake_noises: _Tensor = fake_noises

        model_training = self.model.training
        d_model_training = d_model.training
        self.model.train(True)
        d_model.train(True)

        with self.activation_offloading():
            with self.autocast():
                # Forward pass the real batch
                real_data, real_labels = _prep_batch_and_labels(real_data, real_label, self.device, self.non_blocking)
                dxs2 = d_model(real_data)
                dxs2 = _find_batch_means(dxs2)
                dxs2: _Tensor = dxs2.view(-1)
                dxs2 = dxs2.float()
                # -

                # Forward pass the fake batch
                fake_noises = fake_noises.to(self.device, non_blocking=self.non_blocking)
                fake_batch = self.model(fake_noises)
                fake_batch: _Tensor = fake_batch.float()
                fake_batch, fake_labels = _prep_batch_and_labels(
                    fake_batch, fake_label, self.device, self.non_blocking
                )
                dgzs2 = d_model(fake_batch)
                dgzs2 = _find_batch_means(dgzs2)
                dgzs2: _Tensor = dgzs2.view(-1)
                dgzs2 = dgzs2.float()
                # -
            # end with

            # Find and backward propagate the classic and cluster losses
            lgr, lgf, lgcr, lgcf, lg = self._find_fair_losses(real_labels, fake_labels, dxs2, dgzs2)
            lg.backward()
            # -
        # end with

        self.model.train(model_training)
        d_model.train(d_model_training)

        dx2 = dxs2.mean()
        dgz2 = dgzs2.mean()

        dx_item2 = dx2.item()
        dgz_item2 = dgz2.item()
        lgr_item = lgr.item()
        lgf_item = lgf.item()
        lgcr_item = lgcr.item()
        lgcf_item = lgcf.item()
        lg_item = lg.item()

        results = (
            dx_item2,
            dgz_item2,
            lgr_item,
            lgf_item,
            lgcr_item,
            lgcf_item,
            lg_item,
        )

        return results

    def valid(self, d_model, noises, label):
        """Validates the model with the given args.

        Set the model to evaluation mode.
        Generate a validation batch with the given noises.
        Forward pass the batch to the discriminator model.
        Find the loss.
        Return the average output and the loss.

        Args:
            d_model: A discriminator model.
                Can be on either the CPUs or the GPUs.
                Preferred to be on the GPUs.
                This function will not change the device of d_model.
            noises: Some noises used to generate the validation batch.
                Can be on either the CPUs or GPUs.
                Preferred to be on the CPUs.
            label: A target label.
                Definitely on the CPUs.

        Returns:
            out_mean: Mean( D(G(noises)) ).
                The average output of d_model.
                Definitely on the CPUs.
            loss_val: Loss(D(G(noises)), label).
                The loss of the model.
                Definitely on the CPUs.
        """
        d_model: _Module = d_model
        noises: _Tensor = noises

        model_training = self.model.training
        d_model_training = d_model.training
        self.model.train(False)
        d_model.train(False)

        with self.autocast(), _inference_mode():
            noises = noises.to(self.device, non_blocking=self.non_blocking)
            batch = self.model(noises)
            batch: _Tensor = batch.detach()
        # end with

        batch = batch.float()

        batch, labels = _prep_batch_and_labels(batch, label, self.device, self.non_blocking)

        with self.autocast(), _inference_mode():
            output = d_model(batch)
            output = _find_batch_means(output)
            output: _Tensor = output.detach().view(-1)
        # end with

        output = output.float()

        loss: _Tensor = self.bce_loss(output, labels)

        self.model.train(model_training)
        d_model.train(d_model_training)

        out_mean = output.mean().item()
        loss_val = loss.item()
        return out_mean, loss_val

    def valid_fair(self, d_model, real_data, real_label, fake_noises, fake_label):
        """Fairly validates the model with the given args.

        For use in the Fair Predictive Alternating SGD algorithm by liu-yucheng.
        Set self.model and d_model to evaluation mode.
        For the real batch:
            Forward pass the batch to d_model.
            Find the loss on real.
        For the fake batch:
            Forward pass the noises to self.model to get a fake batch.
            Forward pass the fake batch to d_model.
            Find the loss on fake.
        After finding the 2 losses, find the cluster loss.
        Find the total loss.
        Return the results.

        Args:
            d_model: A discriminator model.
                Can be on either the CPUs or the GPUs.
                Preferred to be on the GPUs.
                This function will not change the device of d_model.
            real_data: A batch of real data.
                Can be on either the CPUs or GPUs.
                Preferred to be on the CPUs.
            real_label: A real target label wrt. G.
                Usually be close to 0.
                Definitely on the CPUs.
            fake_noises: Some fake noises.
                Can be on either the CPUs or GPUs.
                Preferred to be on the CPUs.
            fake_label: A fake target label wrt. G.
                Usually be close to 1.
                Definitely on the CPUs.

        Returns:
            results: A tuple that contains the following items.
            dx_item2, : Mean(D(X)).
                The mean output of D on the real batch.
                Definitely on the CPUs.
            dgz_item2, : Mean( D(G(Z)) ).
                The mean output of D on the fake batch.
                Definitely on the CPUs.
            lgr_item, : Loss(G, X).
                The classic loss of G on the real batch.
                Definitely on the CPUs.
            lgf_item, : Loss(G, G(Z)).
                The classic loss of G on the fake batch.
                Definitely on the CPUs.
            lgcr_item, : Loss(G, Cluster, X).
                The cluster loss of G on the real batch.
                = 50 + 25 * (
                    softsign(wmm_factor * Mean( logit(dxs2) )) - softsign(wmm_factor * Mean( logit(real_labels) ))
                ).
                Softsigned Wasserstein 1 metric mean based on module note reference [3].
                Clamped to range [0, 100].
                Definitely on the CPUs.
            lgcf_item, : Loss(G, Cluster, G(Z)).
                The cluster loss of G on the fake batch.
                = 50 + 25 * (
                    softsign(wmm_factor * Mean( logit(fake_labels) )) - softsign(wmm_factor * Mean( logit(dgzs2) ))
                ).
                Softsigned Wasserstein 1 metric mean based on module note reference [3].
                Clamped to range [0, 100].
                Definitely on the CPUs.
            lg_item: Loss(G).
                = dx_factor * lgr + dgz_factor * lgf + cluster_dx_factor * lgcr + cluster_dgz_factor * lgcf.
                Clamped to range [0, 100].
                Definitely on the CPUs.
        """
        d_model: _Module = d_model
        fake_noises: _Tensor = fake_noises

        model_training = self.model.training
        d_model_training = d_model.training
        self.model.train(False)
        d_model.train(False)

        # Forward pass the real batch

        real_data, real_labels = _prep_batch_and_labels(real_data, real_label, self.device, self.non_blocking)

        with self.autocast(), _inference_mode():
            dxs2 = d_model(real_data)
            dxs2 = _find_batch_means(dxs2)
            dxs2: _Tensor = dxs2.detach().view(-1)
        # end with

        dxs2 = dxs2.float()

        # End
        # Forward pass the fake batch

        with self.autocast(), _inference_mode():
            fake_noises = fake_noises.to(self.device, non_blocking=self.non_blocking)
            fake_batch = self.model(fake_noises)
            fake_batch: _Tensor = fake_batch.detach()
        # end with

        fake_batch = fake_batch.float()
        fake_batch, fake_labels = _prep_batch_and_labels(fake_batch, fake_label, self.device, self.non_blocking)

        with self.autocast(), _inference_mode():
            dgzs2 = d_model(fake_batch)
            dgzs2 = _find_batch_means(dgzs2)
            dgzs2: _Tensor = dgzs2.detach().view(-1)
        # end with

        dgzs2 = dgzs2.float()

        # End

        # Find the classic and cluster losses
        lgr, lgf, lgcr, lgcf, lg = self._find_fair_losses(real_labels, fake_labels, dxs2, dgzs2)

        self.model.train(model_training)
        d_model.train(d_model_training)

        dx2 = dxs2.mean()
        dgz2 = dgzs2.mean()

        dx_item2 = dx2.item()
        dgz_item2 = dgz2.item()
        lgr_item = lgr.item()
        lgf_item = lgf.item()
        lgcr_item = lgcr.item()
        lgcf_item = lgcf.item()
        lg_item = lg.item()

        results = (
            dx_item2,
            dgz_item2,
            lgr_item,
            lgf_item,
            lgcr_item,
            lgcf_item,
            lg_item,
        )

        return results

    def test(self, noises):
        """Tests/Uses the model with the given args.

        Set the model to evaluation mode.
        Generate an image batch with the given noises.
        Return the batch.

        Args:
            noises: Some noises used to generate the batch.
                Can be on either the CPUs or GPUs.
                Preferred to be on the CPUs.

        Returns:
            output: G(noises): The output of the model.
                Definitely on the CPUs.
        """
        noises: _Tensor = noises

        model_training = self.model.training
        self.model.train(False)

        with self.autocast(), _inference_mode():
            noises = noises.to(self.device, non_blocking=self.non_blocking)
            output = self.model(noises)
            output: _Tensor = output.detach()
        # end with

        output = output.float()

        self.model.train(model_training)

        output = output.cpu()
        return output
