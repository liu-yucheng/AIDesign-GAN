"""Fair predictive alternative SGD algorithm.

Based on the GAN training algorithms in [1] and [2].
Added the cluster terms inspired by the GAN training algorithm in [3].
New terms and tweakables added by liu-yucheng.

NOTE: The [*] reference list is in AIDesign-In-Modeling GAN's main README.
"""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import numpy
import torch

from aid_in.gan.libs import contexts, results, utils
from aid_in.gan.libs.algos import algo

# Aliases

_Algo = algo.Algo
_nparray = numpy.array
_rand_bool = utils.rand_bool
_Tensor = torch.Tensor
_TrainContext = contexts.TrainContext
_TrainResults = results.TrainResults

# End of aliases


class FairPredAltSGDAlgo(_Algo):
    """Fair predictive alternative SGD algorithm.

    A variant of predictive alternating SGD algo.
    Features a fairer training and loss calculation process.
    First proposed by liu-yucheng.

    NOTE:
        This algorithm is not yet mathematically validated to be effective.
        However, it yields visually promising results in most AIDesign-In-Modeling GAN project training cases.
    """

    def __init__(self):
        """Initialize the instance."""
        super().__init__()

    def _train_and_step_d(self, real_data, fake_noises, context=None, results=None):
        """Returns (dx, dgz, ldr, ldf, ldcr, ldcf, ld)."""
        c: _TrainContext = self.find_context(context)
        _ = results

        can_predict = c.loops.train.index > 0

        if can_predict:
            c.mods.g.predict()

        c.mods.d.clear_grads()
        train_results = c.mods.d.train_fair(c.mods.g.model, real_data, c.labels.real, fake_noises, c.labels.fake)
        c.mods.d.step_optim()

        if can_predict:
            c.mods.g.restore()

        return train_results

    def _train_and_step_g(self, real_data, fake_noises, context=None, results=None):
        """Returns (dx2, dgz2, lgr, lgf, lgcr, lgcf, lg)."""
        c: _TrainContext = self.find_context(context)
        _ = results

        can_predict = c.loops.train.index > 0

        if can_predict:
            c.mods.d.predict()

        c.mods.g.clear_grads()
        train_results = c.mods.g.train_fair(c.mods.d.model, real_data, c.labels.fake, fake_noises, c.labels.real)
        c.mods.g.step_optim()

        if can_predict:
            c.mods.d.restore()

        return train_results

    def _train_d_and_g(self, context=None, results=None):
        """Train the d and g."""
        c: _TrainContext = self.find_context(context)
        r: _TrainResults = self.find_results(results)

        r.logln("Started training discriminator and generator")

        lds = []
        lgs = []
        c.collapses.batch_count = 0
        c.loops.train.index = 0

        for real_batch in c.data.train.loader:
            # Prepare training materials
            real_data, real_indices = real_batch
            real_data: _Tensor
            _ = real_indices

            batch_size = real_data.size()[0]
            # print(f"[Debug] Batch size: {batch_size}")

            fake_noises = c.mods.g.gen_noises(batch_size)

            # Filp a coin to determine whether to reverse the training order
            reverse_order = _rand_bool()

            if reverse_order:
                # Train G, and then train D
                g_results = self._train_and_step_g(real_data, fake_noises, context, results)
                d_results = self._train_and_step_d(real_data, fake_noises, context, results)
            else:  # elif not reverse order:
                # Train D, and then train G (original order)
                d_results = self._train_and_step_d(real_data, fake_noises, context, results)
                g_results = self._train_and_step_g(real_data, fake_noises, context, results)

            # Parse the training results
            dx, dgz, ldr, ldf, ldcr, ldcf, ld = d_results
            dx2, dgz2, lgr, lgf, lgcr, lgcf, lg = g_results

            # Detect training collapse
            batch_collapsed = ld >= c.collapses.max_loss or lg >= c.collapses.max_loss

            if batch_collapsed:
                c.collapses.batch_count += 1

            # Update the statistics
            c.latest.dx = dx
            c.latest.dgz = dgz
            c.latest.ldr = ldr
            c.latest.ldf = ldf
            c.latest.ldcr = ldcr
            c.latest.ldcf = ldcf
            c.latest.ld = ld

            c.latest.dx2 = dx2
            c.latest.dgz2 = dgz2
            c.latest.lgr = lgr
            c.latest.lgf = lgf
            c.latest.lgcr = lgcr
            c.latest.lgcf = lgcf
            c.latest.lg = lg

            lds.append(ld)
            lgs.append(lg)
            r.log_batch_v3("t")

            c.loops.train.index += 1
        # end for

        epoch_collapsed = c.collapses.batch_count >= c.collapses.max_batch_count

        if epoch_collapsed:
            c.collapses.epochs.append((c.loops.iter_.index, c.loops.epoch.index))
            r.logln("Epoch collapsed")

        epoch_ld = _nparray(lds).mean()
        epoch_lg = _nparray(lgs).mean()
        c.losses.train.d.append(epoch_ld)
        c.losses.train.g.append(epoch_lg)
        r.log_epoch_loss("td")
        r.log_epoch_loss("tg")

    def _valid_d_and_g(self, context=None, results=None):
        """Valid the d and g."""
        c: _TrainContext = self.find_context(context)
        r: _TrainResults = self.find_results(results)

        r.logln("Started validating discriminator and generator")

        lds = []
        lgs = []
        c.loops.valid.index = 0

        for real_batch in c.data.valid.loader:
            real_data, real_indices = real_batch
            real_data: _Tensor
            _ = real_indices

            fake_noises = c.noises.valid[c.loops.valid.index]

            d_valid_results = c.mods.d.valid_fair(c.mods.g.model, real_data, c.labels.real, fake_noises, c.labels.fake)
            g_valid_results = c.mods.g.valid_fair(c.mods.d.model, real_data, c.labels.fake, fake_noises, c.labels.real)

            dx, dgz, ldr, ldf, ldcr, ldcf, ld = d_valid_results
            dx2, dgz2, lgr, lgf, lgcr, lgcf, lg = g_valid_results

            lds.append(ld)
            lgs.append(lg)

            c.latest.dx = dx
            c.latest.ldr = ldr
            c.latest.dgz = dgz
            c.latest.ldf = ldf
            c.latest.ldcr = ldcr
            c.latest.ldcf = ldcf
            c.latest.ld = ld

            c.latest.dx2 = dx2
            c.latest.lgr = lgr
            c.latest.dgz2 = dgz2
            c.latest.lgf = lgf
            c.latest.lgcr = lgcr
            c.latest.lgcf = lgcf
            c.latest.lg = lg

            r.log_batch_v3("v")

            c.loops.valid.index += 1
        # end for

        epoch_ld = _nparray(lds).mean()
        epoch_lg = _nparray(lgs).mean()

        c.losses.valid.d.append(epoch_ld)
        c.losses.valid.g.append(epoch_lg)

        r.log_epoch_loss("vd")
        r.log_epoch_loss("vg")

    def _save_best_d_and_g(self, context=None, results=None):
        """Save the best d and g."""
        c: _TrainContext = self.find_context(context)
        r: _TrainResults = self.find_results(results)

        r.log_best_losses("d")
        r.log_best_losses("g")

        curr_ld = c.losses.valid.d[-1]
        curr_lg = c.losses.valid.g[-1]

        if c.bests.d is None or curr_ld <= c.bests.d:
            c.bests.d = curr_ld
        if c.bests.g is None or curr_lg <= c.bests.g:
            c.bests.g = curr_lg

        epoch_number = int(c.progress.completed_epoch_count) + 1
        c.progress.completed_epoch_count = epoch_number
        epoch_collapsed = False

        if len(c.collapses.epochs) > 0:
            epoch_collapsed = (
                c.loops.iter_.index,
                c.loops.epoch.index,
            ) == c.collapses.epochs[-1]

        if epoch_collapsed:
            c.mods.d.load()
            r.log_model_action("load", "d")
            c.mods.g.load()
            r.log_model_action("load", "g")
        else:
            training_state = c.export_training_state()
            c.mods.d.save(
                training_state=training_state,
                epoch_number=epoch_number,
            )
            r.log_model_action("save", "d")
            c.mods.g.save(
                training_state=training_state,
                epoch_number=epoch_number,
            )
            r.log_model_action("save", "g")
        # end if

    def _run_norm_epoch(self, context=None, results=None):
        """Run the normalize epoch."""
        _ = context
        r: _TrainResults = self.find_results(results)

        r.log_epoch("Started", "")
        self._noise_before_epoch(context, results)
        self._train_d_and_g(context, results)
        self._valid_d_and_g(context, results)
        self._save_best_d_and_g(context, results)
        r.save_disc_losses()
        r.save_gen_losses()
        r.save_gen_images()
        r.save_tvg_fig()
        r.logln("--")
        r.flushlogs()

    def _run_iter(self, context=None, results=None):
        """Run the iter."""
        c: _TrainContext = self.find_context(context)
        _ = results

        c.loops.epoch.index = 0

        while c.loops.epoch.index < c.loops.epoch.count:
            try:
                self._run_norm_epoch(context, results)
                c.loops.epoch.index += 1
            except Exception as exception:
                if c.loops.retrial.index < c.loops.retrial.max_count:
                    self._run_retrial_prep(context, results)
                    c.loops.retrial.index += 1
                else:
                    raise exception
                # end if
            # end try
        # end while

    def start(self, context=None, results=None):
        """Starts the algorithm.

        Args:
            context: optional context
            results: optional results
        """
        super().start(context, results)

        c: _TrainContext = self.find_context(context)
        r: _TrainResults = self.find_results(results)

        info = str("Started fair predictive alternating SGD algorithm\n-")

        r.logln(info)
        r.log_pred_factor()

        has_fairness = c.mods.d.has_fairness
        has_fairness = has_fairness and c.mods.g.has_fairness

        if has_fairness:
            r.log_fairness()

        r.logln("-")
        r.save_train_images()
        r.save_valid_images()
        r.save_images_before_train()

        c.loops.iter_.index = 0

        while c.loops.iter_.index < c.loops.iter_.count:
            boundary = float(c.progress.completed_epoch_count)
            boundaries = c.progress.iteration_boundaries

            if len(boundaries) == 0 or boundaries[-1] != boundary:
                boundaries.append(boundary)
            # end if

            r.log_iter("Started")
            self._noise_before_iter(context, results)
            self._run_iter(context, results)
            r.logln("-")
            r.flushlogs()
            c.loops.iter_.index += 1
        # end while

        info = str("-\nCompleted fair predictive alternating SGD algorithm")

        r.logln(info)
