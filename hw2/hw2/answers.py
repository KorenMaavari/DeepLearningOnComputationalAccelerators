r"""
Use this module to write your answers to the questions in the notebook.

Note: Inside the answer strings you can use Markdown format and also LaTeX
math (delimited with $$).
"""

# ==============
# Part 1 (Backprop) answers

part1_q1 = r"""
**Your answer:**

We have $Y = XW^\top + b$ where $X$ is $(64 \times 1024)$, $W$ is $(512 \times 1024)$ and $Y$ is $(64 \times 512)$, so $Y_{n,o} = \sum_i X_{n,i} W_{o,i} + b_o$.

1. The Jacobian has an element for every pair of (output element, input element), so its shape is $(N, D_{out}, N, D_{in}) = (64, 512, 64, 1024)$. That's about $2.1 \cdot 10^9$ numbers (around 8.6 GB in float32).

2. From the formula of $Y$:

$$
\frac{\partial Y_{n,o}}{\partial X_{m,i}} =
\begin{cases}
W_{o,i}, & n = m \\
0, & n \ne m
\end{cases}
$$

So as a $64 \times 64$ grid of $(512 \times 1024)$ blocks, block $(n,m)$ is $W$ if $n = m$ and zero otherwise. What we can say for sure:

- It is **block diagonal**. Output sample $n$ depends only on input sample $n$, so 4032 of the 4096 blocks are zero.
- All the blocks on the diagonal are **the same matrix**, $W$.
- It doesn't depend on $X$ at all, because the layer is linear in $X$.

3. **Yes.** All the information is in one block, so we don't need to store the whole tensor. We could keep only the diagonal blocks, which is a $(64, 512, 1024)$ tensor, but since they are all equal it's enough to keep one of them. That's just $W$, with shape $(512, 1024)$, which is $N^2 = 4096$ times smaller (and $W$ is already saved in the layer anyway).

4. By the chain rule:

$$
\delta X_{m,i} = \sum_{n,o} \delta Y_{n,o} \frac{\partial Y_{n,o}}{\partial X_{m,i}} = \sum_{o} \delta Y_{m,o} W_{o,i}
$$

which is just a matrix multiplication:

$$
\delta X = \delta Y \, W
$$

The shapes are $(64 \times 512) \cdot (512 \times 1024) = (64 \times 1024)$, the same as $X$. This is what we did in `Linear.backward` (`dx = dout @ self.w`).

5. $\frac{\partial Y_{n,o}}{\partial W_{p,i}} = X_{n,i}$ if $o = p$ and $0$ otherwise, so the shape of the Jacobian is $(N, D_{out}, D_{out}, D_{in}) = (64, 512, 512, 1024)$, about $1.7 \cdot 10^{10}$ numbers. As a block matrix (same way as in 2) it is a $64 \times 512$ grid of blocks, and **every block has the shape of $W$, $(512 \times 1024)$**. Block $(n,p)$ is all zeros except row $p$, which is $x_n^\top$. Again we would only compute the VJP: $\delta W = \delta Y^\top X$.

"""

part1_q2 = r"""
**Your answer:**

**Yes.** Gradient descent only uses the slope (first derivative) and the same step size $\eta$ in every direction. The second derivative (the Hessian $H$) gives us the curvature, so we can choose a better step for each direction.

If we take the second order Taylor approximation of the loss

$$
L(w) \approx L(w_0) + \nabla L(w_0)^\top (w - w_0) + \frac{1}{2}(w - w_0)^\top H (w - w_0)
$$

and set its gradient to zero, we get Newton's step:

$$
w^* = w_0 - H^{-1} \nabla L(w_0)
$$

A scenario where it helps is an ill-conditioned loss, for example $L(w) = \frac{1}{2}(100 w_1^2 + w_2^2)$, so $H = \text{diag}(100, 1)$. With GD we need $\eta < 2/100$, otherwise the $w_1$ direction diverges. But with such a small $\eta$ the $w_2$ direction is very slow: with $\eta = 0.01$ it only shrinks by $0.99$ every step, so it takes about 460 steps to make it 100 times smaller. Newton's step gives $w_0 - H^{-1} H w_0 = 0$, the minimum in one step.

Even if we keep the direction of the gradient $g$, the curvature tells us the best step size along it:

$$
L(w - \eta g) \approx L(w) - \eta \|g\|^2 + \frac{1}{2}\eta^2 g^\top H g \quad \Rightarrow \quad \eta^* = \frac{\|g\|^2}{g^\top H g}
$$

For example in 1D with $L = \frac{1}{2} a w^2$, GD converges only for $0 < \eta < 2/a$, and $\eta^* = 1/a$ gets to the minimum in one step. The Hessian can also tell us if we are at a saddle point (negative eigenvalues).

The problem is that in deep networks $H$ has $P^2$ entries ($P$ is the number of parameters, millions) and inverting it costs $O(P^3)$. With mini-batches it is also very noisy, and since the loss is not convex a Newton step can even go towards a saddle point. That's why in practice we use cheap approximations of the curvature, like RMSProp and Adam (a different step size for every parameter) or L-BFGS.

"""


# ==============
# Part 2 (Optimization) answers


def part2_overfit_hp():
    wstd, lr, reg = 0, 0, 0
    # TODO: Tweak the hyperparameters until you overfit the small dataset.
    # ====== YOUR CODE: ======
    wstd = 0.1
    lr = 0.05
    reg = 0
    # ========================
    return dict(wstd=wstd, lr=lr, reg=reg)


def part2_optim_hp():
    wstd, lr_vanilla, lr_momentum, lr_rmsprop, reg, = (
        0,
        0,
        0,
        0,
        0,
    )

    # TODO: Tweak the hyperparameters to get the best results you can.
    # You may want to use different learning rates for each optimizer.
    # ====== YOUR CODE: ======
    wstd = 0.1
    lr_vanilla = 0.03
    lr_momentum = 0.003
    lr_rmsprop = 0.0004
    reg = 0.0005
    # ========================
    return dict(
        wstd=wstd,
        lr_vanilla=lr_vanilla,
        lr_momentum=lr_momentum,
        lr_rmsprop=lr_rmsprop,
        reg=reg,
    )


def part2_dropout_hp():
    wstd, lr, = (
        0,
        0,
    )
    # TODO: Tweak the hyperparameters to get the model to overfit without
    # dropout.
    # ====== YOUR CODE: ======
    wstd, lr = 0.1, 0.002
    # ========================
    return dict(wstd=wstd, lr=lr)


part2_q1 = r"""
**Your answer:**

1. **Yes, it matches what we expected.**
    - **No dropout:** the model overfits. The train accuracy keeps going up to about 95% (95.2% at the last epoch in my run) and the train loss goes down to about 0.24, but the test accuracy peaks very early (23.9% at epoch 7) and then goes down to about 21%. The test loss is lowest after 2-3 epochs (about 2.4) and then goes up to about 3.1. The model has about 1.2M parameters and only 400 training images, so it can memorize them, and on the test set it becomes very confident about wrong predictions.
    - **Dropout 0.4:** the training is slower and noisier (train accuracy 72.8% and train loss around 0.8 at the end), because every forward pass removes 40% of the hidden units, which makes memorizing much harder. But the test accuracy is the best of the three for most of the training (28.0% at the end vs. 21.1% without dropout), and the test loss stays lower (about 2.1-2.3) and goes up only slowly. So the gap between train and test is much smaller.

    This is what dropout should do: a unit can't rely on specific other units (co-adaptation), and it's like training an ensemble of many smaller networks and using their average at test time.

2. With **dropout 0.8** the model underfits. In every forward pass only about 80 of the 400 hidden units are kept (and multiplied by 5), so training is very noisy. The noise of the inverted dropout output is $\text{Var}[\frac{m}{1-p}x] = \frac{p}{1-p}x^2$, which is $0.67x^2$ for $p=0.4$ but $4x^2$ for $p=0.8$, 6 times more. The train accuracy stays around 17-26% (23.5% at the end) and the train loss around 2.0-2.2, not much lower than $\ln 10 \approx 2.3$ of a uniform guess, so it can't even fit the training set. The test accuracy is low and jumps around (23.0% at the end), worse than with 0.4. Its test loss is actually the lowest and flattest (about 2.15), because its predictions are close to uniform, so it is never very confident about a wrong answer (see question 2).

So no dropout overfits (high variance), 0.8 underfits (high bias), and 0.4 is the best here. (The test set has only 800 images, so differences of 1-2% are noise. Also, the seed is set only once before the loop, so the three models also start from different weights.)

"""

part2_q2 = r"""
**Your answer:**

**Yes, it's possible.** The accuracy only checks if the correct class has the highest score (which side of the decision boundary the sample is on), but the cross-entropy $-\log \hat{p}_y$ also depends on **how confident** the model is. So the loss can go down because the model gets more confident on samples it already gets right, or "less wrong" on samples it gets wrong. At the same time a few samples that were close to the boundary can move to the wrong side, and each of them adds only a little to the loss.

For example, 4 test samples, where the numbers are the probabilities of the correct class (a sample is correct if its number is above 0.5):

- epoch 1: $0.95, 0.55, 0.52, 0.02$, accuracy 75%, loss $\frac{1}{4}\sum -\ln \hat{p}_y = 1.304$
- epoch 2: $0.95, 0.48, 0.51, 0.18$, accuracy 50%, loss $0.793$
- epoch 3: $0.95, 0.49, 0.48, 0.40$, accuracy 25%, loss $0.604$

In every epoch one sample moves to the wrong side, but that costs very little loss (for example $-\ln 0.48 + \ln 0.55 \approx 0.14$). Sample 4 is still wrong, but its loss goes down a lot, from $-\ln 0.02 = 3.91$ to $-\ln 0.40 = 0.92$. So the loss goes down for two epochs while the accuracy also goes down.

"""

part2_q3 = r"""
**Your answer:**

1. **Similarities:** both are first order iterative methods with the update $\theta \leftarrow \theta - \eta g$, where $g$ is the gradient of the loss $L(\theta) = \frac{1}{N}\sum_i \ell_i(\theta)$ or an estimate of it. Both need a learning rate and can be used with momentum, regularization etc. The SGD gradient is an unbiased estimate of the GD gradient: $\mathbb{E}_B[\nabla L_B] = \nabla L$.

    **Differences:**
    - GD computes the exact gradient on the whole dataset, so every step costs $O(N)$ and there is only one update per epoch. SGD uses one sample or a mini-batch, so every step costs $O(B)$ and there are $N/B$ updates per epoch.
    - GD needs the whole dataset in every step, SGD needs only one batch in memory, so it also works with huge datasets or data that keeps coming.
    - The GD gradient is deterministic and the loss goes down smoothly (for a small enough $\eta$). The SGD gradient is noisy (variance $\propto 1/B$), so the loss jumps around and it doesn't settle exactly at the minimum unless we decrease $\eta$.
    - The noise of SGD can actually help: it helps to escape saddle points and sharp minima, and it tends to find wider minima that generalize better. GD can get stuck on plateaus and saddle points.
    - In practice SGD usually gets to a good solution much faster, because many cheap noisy steps are better than one expensive exact step.

2. **Yes.** In GD there is no noise to average out, but momentum also helps with ill-conditioning, which is a property of the loss surface and not of the noise. In flat directions, where the gradient keeps the same sign, the velocity builds up and the effective step gets to $\eta/(1-\mu)$ (10 times bigger for $\mu = 0.9$). In steep directions, where the gradient changes sign every step (zig-zag), the velocity cancels out and the oscillations get smaller. For example, on a quadratic with condition number $\kappa = 100$, GD with the best $\eta$ shrinks the error by $\frac{\kappa-1}{\kappa+1} \approx 0.98$ per step and needs about 690 steps to make it $10^6$ times smaller, while tuned momentum shrinks it by $\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1} \approx 0.82$ per step, about 69 steps. The downside is one more hyperparameter and possible overshooting.

3.1. **Yes** (up to a constant). We don't change $\theta$ between the forward passes, and the derivative is linear, so the gradient of the sum is the sum of the gradients. If we split the data into disjoint batches $B_1, \dots, B_K$ and every batch loss is a mean, $L_k = \frac{1}{|B_k|}\sum_{i \in B_k} \ell_i$, then:

$$
\nabla_\theta \sum_{k=1}^{K} L_k = \sum_{k=1}^{K} \frac{1}{|B_k|} \sum_{i \in B_k} \nabla \ell_i
$$

If all batches have the same size $b = N/K$, this is $\frac{1}{b}\sum_{i=1}^{N} \nabla \ell_i = K \nabla L$, the GD direction multiplied by $K$ (like GD with learning rate $K\eta$). If we multiply every batch loss by $\frac{|B_k|}{N}$, we get exactly $\nabla L$, also when the batches have different sizes. (It's not exact if the model has layers that depend on the batch, like batchnorm in train mode.)

3.2. To call `backward()` on the sum of the losses, autograd has to keep the computation graph of **every** forward pass, with all the activations saved for the backward, until we call it. The sum holds references to all these graphs, so memory grows with every batch until it runs out, even though every batch alone fits in memory.

3.3. Call `backward()` right after the forward pass of each batch (gradient accumulation). After `backward()` the graph of the batch is freed, and PyTorch adds the gradients into `.grad`. After the last batch we do one `optimizer.step()`. Because of 3.1, if we weight each batch by $\frac{|B_k|}{N}$ the accumulated gradient is exactly the GD gradient, and we only need memory for one batch:

```python
optimizer.zero_grad()
for X, y in dl:
    loss = loss_fn(model(X), y) * len(y) / N
    loss.backward()  # the graph of this batch is freed here
optimizer.step()
```

If we want to keep the total loss for printing, we should use `loss.item()` so we don't hold the graph again.

"""


# ==============


# ==============
# Part 3 (MLP) answers


def part3_arch_hp():
    n_layers = 0  # number of layers (not including output)
    hidden_dims = 0  # number of output dimensions for each hidden layer
    activation = "none"  # activation function to apply after each hidden layer
    out_activation = "none"  # activation function to apply at the output layer
    # TODO: Tweak the MLP architecture hyperparameters.
    n_layers = 3
    hidden_dims = 32
    activation = "relu"
    out_activation = "none"

    return dict(
        n_layers=n_layers,
        hidden_dims=hidden_dims,
        activation=activation,
        out_activation=out_activation,
    )


def part3_optim_hp():
    import torch.nn
    import torch.nn.functional

    loss_fn = None  # One of the torch.nn losses
    lr, weight_decay, momentum = 0, 0, 0  # Arguments for SGD optimizer
    # TODO:
    #  - Tweak the Optimizer hyperparameters.
    #  - Choose the appropriate loss function for your architecture.
    #    What you returns needs to be a callable, so either an instance of one of the
    #    Loss classes in torch.nn or one of the loss functions from torch.nn.functional.
    # ====== YOUR CODE: ======
    loss_fn = torch.nn.CrossEntropyLoss()
    lr, weight_decay, momentum = 0.05, 0.0001, 0.9
    # ========================
    return dict(lr=lr, weight_decay=weight_decay, momentum=momentum, loss_fn=loss_fn)


part3_q1 = r"""
**Your answer:**

1. The three types of error:
    - **Optimization error:** the gap between the training loss that our training actually reached and the lowest training loss that is possible with this model (architecture). For example, when the optimizer gets stuck, the learning rate is bad or we didn't train for enough epochs.
    - **Generalization error:** the gap between the loss on new data (the real distribution) and the loss on the training set. It happens because we fit a finite training set (overfitting), or, like here, because the data we evaluate on comes from a different distribution than the training data.
    - **Approximation error:** how much worse the best possible model from our hypothesis class is than the best possible predictor at all. It happens when the model is not expressive enough for the right decision boundary (for example a linear model on the moons).

2. For our first model:
    - **Optimization error - low.** The train accuracy gets to 92.4% after 2 epochs and then stays around 93-94%, and the train loss goes down from 0.335 to about 0.15 by epoch 5 and stays flat. The ~6% of errors that are left are in the area where the two noisy moons overlap, which no classifier can separate. So I wouldn't try to improve the optimization.
    - **Generalization error - high.** The validation accuracy is lower than the train accuracy and jumps around between about 84% and 90% (85.5% at the last epoch vs. 93.6% on train), and the validation loss is also higher and noisier. We can see the reason in the data plots: because of `shuffle=False`, the training set has all 4,000 points rotated by 10 degrees and only 1,333 points rotated by 50 degrees, while the validation set is the other 2,667 points rotated by 50 degrees. So the model mostly learned the 10 degrees data. The decision boundary has an area of class 0 (around $(1, 0.4)$) that fits the training data but covers many class 1 points of the validation set, and in the validation confusion matrix most of the errors are false negatives (13.2% of the validation samples vs. 4.1% on train). This is not classic memorization (the model is small and doesn't get to 100% on train), it's a distribution shift. I would take measures here: mix the data before the split, augment with rotations, choose the threshold on the validation set (with the ROC threshold the validation accuracy went up to 92.65%) and use early stopping.
    - **Approximation error - low.** The decision boundary is non-linear and follows the S shape between the two moons, and the train accuracy is close to the best possible because of the noise. An MLP with 3 hidden layers of 32 units is expressive enough for this (in the architecture experiment bigger models were not better on the test set). A high approximation error would look like a too simple boundary (like a straight line) together with low train accuracy, which is not what we see.

"""

part3_q2 = r"""
**Your answer:**

$FPR = \frac{FP}{FP+TN}$ is the fraction of the negatives that we classified as positive, and $FNR = \frac{FN}{FN+TP}$ is the fraction of the positives that we missed. If we raise the threshold we predict positive less often, so FPR goes down and FNR goes up, and the opposite when we lower it.

**Optimizing for FPR (at the cost of a higher FNR):** a spam filter, where positive = spam. A false positive means that a real mail, maybe an important one like a job offer, goes to the spam folder and the user never sees it. A false negative is just a spam mail in the inbox that the user can delete. So a false positive is much worse, and we would use a higher threshold.

**Optimizing for FNR (at the cost of a higher FPR):** a screening test for a dangerous disease that can be treated if found early, where positive = sick. A false negative means that a sick person is sent home without treatment, which can be fatal, while a false positive only means another test that is cheap and safe. So here we would use a lower threshold.

In general, if we know how much each error costs, we should choose the threshold that minimizes the expected cost, and not necessarily the point closest to $(0,1)$ on the ROC curve, which assumes both errors cost the same.

"""

part3_q3 = r"""
**Your answer:**

In all the configurations the test accuracy (with the threshold we chose) ended up between 89% and 90.5%. The test data is the noisiest (noise 0.3), so the classes overlap a lot and around 90% is close to the best possible there. That's why most of the differences between the architectures are seen in the decision boundaries and in the validation accuracy (the "valid_acc" in the plots is at threshold 0.5, from the last epoch).

1. **Fixed depth, width changes (columns).** More units in every layer means more "pieces" that the next layer can combine, so the boundary can be more complex. With width 2 the boundary is a smooth curve with one bend: it separates most of the two moons but cuts through the tips. With width 8 and 32 the boundary follows the S shape between the moons and goes around the tips. The validation accuracy goes up with the width at every depth (in my run, for widths 2, 8, 32: depth 1 got 89.1, 90.6, 93.0, depth 2 got 90.7, 91.4, 93.9 and depth 4 got 83.9, 87.0, 91.5). On the test set the difference is small (depth 1: 89.6, 90.1, 90.5), because of the noise limit.

2. **Fixed width, depth changes (rows).** Going from depth 1 to depth 2 helped at every width (validation 89.1 to 90.7, 90.6 to 91.4 and 93.0 to 93.9). Stacking layers lets the network bend and fold the input space, so even with 2 units per layer it can make an S shaped boundary, which we can see in the width 2 row. But depth 4 was worse than depth 2 on the validation set (83.9, 87.0, 91.5) and needed the most extreme thresholds (0.14, 0.09, 0.19). Its boundaries are more angular and fit the 10 degrees training data more. With only 10 epochs, deeper and narrow tanh networks are harder to train: the gradient goes through more saturating layers, and narrow layers lose information. After choosing the threshold their test accuracy was fine again (89.2, 90.5, 90.5). So for this simple 2D problem depth 2 was the best.

3. First, the two models don't have exactly the same number of parameters. Depth 1, width 32 has $2 \cdot 32 + 32 + 32 \cdot 2 + 2 = 162$ and depth 4, width 8 has $(2 \cdot 8 + 8) + 3 \cdot (8 \cdot 8 + 8) + (8 \cdot 2 + 2) = 258$. What is the same is the number of hidden units ($1 \cdot 32 = 4 \cdot 8 = 32$). Both got the same test accuracy after threshold selection (90.5%), but the shallow and wide model was better: 93.0% vs. 87.0% on validation, its threshold was 0.38 (close to 0.5) vs. 0.09, and on the test set with threshold 0.5 it got 90.6% vs. 86.55%. Deep networks can in theory represent more complex functions with the same number of parameters, but this problem doesn't need it, one layer of 32 units is enough for this smooth boundary. The deep and narrow network is harder to optimize (4 tanh layers of width 8), and in 10 epochs it got a boundary that fits the training distribution more.

4. **Yes, it improved the test results.** We also checked the test accuracy of the same models with threshold 0.5. Choosing the threshold improved it in 7 of the 9 configurations, by up to 4.1% (depth 4, width 2: from 85.05% to 89.15%, and depth 4, width 8: from 86.55% to 90.5%). For the other two (depth 1 and 2 with width 32) it stayed about the same (-0.15% and 0%). The first model in the notebook also improved on the test set, from 85.45% to 90.2%. All the thresholds we got are below 0.5. The models were trained mostly on the 10 degrees data, so on the rotated data they predict class 1 too rarely, and most of the errors at threshold 0.5 are false negatives (we can see it in the validation confusion matrix). Lowering the threshold turns many false negatives into true positives and adds fewer new false positives. When FPR and FNR were already balanced at 0.5 (like depth 2, width 32), moving the threshold only traded one error for the other. It worked on the test set because the test data (rotated by 40 degrees) is much more similar to the validation data (50 degrees) than to most of the training data. If the validation set was not similar to the test set, choosing the threshold on it could also make things worse.

"""

# ==============
# Part 4 (CNN) answers


def part4_optim_hp():
    import torch.nn
    import torch.nn.functional

    loss_fn = None  # One of the torch.nn losses
    lr, weight_decay, momentum = 0, 0, 0  # Arguments for SGD optimizer
    # TODO:
    #  - Tweak the Optimizer hyperparameters.
    #  - Choose the appropriate loss function for your architecture.
    #    What you returns needs to be a callable, so either an instance of one of the
    #    Loss classes in torch.nn or one of the loss functions from torch.nn.functional.
    # ====== YOUR CODE: ======
    loss_fn = torch.nn.CrossEntropyLoss()
    lr, weight_decay, momentum = 0.01, 0, 0.9
    # ========================
    return dict(lr=lr, weight_decay=weight_decay, momentum=momentum, loss_fn=loss_fn)


part4_q1 = r"""
**Your answer:**

The regular block is two $3 \times 3$ convs with $256 \to 256$ channels. The bottleneck block is a $1 \times 1$ conv $256 \to 64$, a $3 \times 3$ conv $64 \to 64$ and a $1 \times 1$ conv $64 \to 256$. In both the skip connection is the identity, so it has no parameters.

1. A $K \times K$ conv from $C_{in}$ to $C_{out}$ channels has $K^2 C_{in} C_{out}$ weights and $C_{out}$ biases.

Regular block, each conv has $3 \cdot 3 \cdot 256 \cdot 256 + 256 = 590{,}080$ parameters, so:

$$
2 \cdot 590{,}080 = 1{,}180{,}160
$$

Bottleneck block:

$$
(1 \cdot 1 \cdot 256 \cdot 64 + 64) + (3 \cdot 3 \cdot 64 \cdot 64 + 64) + (1 \cdot 1 \cdot 64 \cdot 256 + 256) = 16{,}448 + 36{,}928 + 16{,}640 = 70{,}016
$$

So the regular block has about 16.9 times more parameters.

2. With padding that keeps the size, a conv computes $H \cdot W \cdot C_{out}$ outputs, and each of them is a dot product of length $K^2 C_{in}$. So it costs about $HW \cdot K^2 C_{in} C_{out}$ multiply-adds, which is the number of weights times the number of pixels (every weight is used at every pixel). The regular block needs about $1.18 \cdot 10^6 \cdot HW$ operations and the bottleneck about $7 \cdot 10^4 \cdot HW$, around 17 times less. The ReLUs and the addition of the skip are only $O(C \cdot HW)$, which is negligible. That's why bottlenecks are used in the deeper ResNets: for the same cost the network can be deeper.

3. Ability to combine the input:
    1. **Spatially:** the regular block has two $3 \times 3$ convs, so every output pixel sees a $5 \times 5$ area of the input. In the bottleneck only the middle conv is $3 \times 3$ (a $1 \times 1$ conv sees only one pixel), so it sees only a $3 \times 3$ area. The regular block combines more spatial information.
    2. **Across feature maps:** in both blocks every conv mixes all the channels (every output channel is a weighted sum of all the input channels). The regular block does it twice with all 256 channels. The bottleneck mixes the channels 3 times (the $1 \times 1$ convs only mix channels), but everything has to go through only 64 channels. So at every pixel the output of its main path can only be in a space of dimension 64 at most (spanned by the columns of the last $1 \times 1$ conv), while the regular block can give any vector in $\mathbb{R}^{256}$. The bottleneck combines the channels in a compressed way, so each block is less expressive, but it's much cheaper, so we can use more blocks.

"""


part4_q2 = r"""
**Your answer:**

1. $y_1 = M x_1$, so $y_i = \sum_j M_{ij} x_j$ and $\frac{\partial y_i}{\partial x_j} = M_{ij}$. By the chain rule:

$$
\frac{\partial L}{\partial x_j} = \sum_i \frac{\partial L}{\partial y_i} \frac{\partial y_i}{\partial x_j} = \sum_i M_{ij} \frac{\partial L}{\partial y_i}
\quad \Rightarrow \quad
\frac{\partial L}{\partial x_1} = M^\top \frac{\partial L}{\partial y_1}
$$

2. $y_2 = x_2 + M x_2 = (I + M) x_2$. Here $M$ has to be square ($m = n$), otherwise we can't add $x_2$. Now $\frac{\partial y_i}{\partial x_j} = \delta_{ij} + M_{ij}$, so:

$$
\frac{\partial L}{\partial x_2} = (I + M)^\top \frac{\partial L}{\partial y_2} = \frac{\partial L}{\partial y_2} + M^\top \frac{\partial L}{\partial y_2}
$$

3. Say we stack $k$ such layers and $g$ is the gradient at the top.

**Without skip connections** we get $\frac{\partial L}{\partial x_1} = M_1^\top M_2^\top \cdots M_k^\top g$, so $\|\frac{\partial L}{\partial x_1}\| \le \|M_1\| \cdots \|M_k\| \cdot \|g\|$. If the matrices are small ($\|M_l\| \le \rho < 1$), this goes to zero exponentially with the depth, and the first layers get almost no gradient. (Small note: $|M_{ij}| < 1$ alone is not enough for $\|M\| < 1$. For example, the $2 \times 2$ matrix with all entries 0.9 has norm 1.8. The entries need to be really small, for example $|M_{ij}| < 1/\sqrt{mn}$ gives $\|M\|_2 \le \|M\|_F < 1$, and this is the scale of Xavier init, $O(1/\sqrt{n})$.)

**With skip connections** we get $\frac{\partial L}{\partial x_1} = (I + M_1^\top)(I + M_2^\top) \cdots (I + M_k^\top) g$, and if we open the product:

$$
\frac{\partial L}{\partial x_1} = g + \sum_{l} M_l^\top g + \sum_{l < l'} M_l^\top M_{l'}^\top g + \dots + M_1^\top \cdots M_k^\top g
$$

The first term is the gradient from the top, passed down **as is** through the skip connections, no matter how deep the network is. The products of the small matrices only add small corrections, and they can't cancel this direct path. For example in 1D with $|M| = 0.1$ and 20 layers, without skips the gradient is multiplied by $0.1^{20} = 10^{-20}$, and with skips by $(1 \pm 0.1)^{20}$, which is between 0.12 and 6.7.

So the skip connections work like a "highway" for the gradient: every layer gets a direct signal from the loss, and that's why very deep ResNets can still be trained while plain networks of the same depth can't.

"""

# ==============

# ==============
# Part 5 (CNN Experiments, Optional) answers


part5_q1 = r"""
**Your answer:**

**1.** In our runs more depth did not help. The best test accuracy of each run was:

| | L=2 | L=4 | L=8 | L=16 |
|---|---|---|---|---|
| K=32 | 71.7% | 72.1% | 63.8% | 10.2% |
| K=64 | 72.7% | 72.0% | 10.2% | 10.2% |

The best depths were L=2 and L=4.
We think small depth worked best because these networks are easy to train. The gradient passes through only a few layers so the first layers also learn fast. A deeper network can describe more complex functions but this only helps if the training works. With L=8 and K=32 the network did learn but it was slower and it stopped at a lower accuracy.
L=2 and L=4 also had overfitting. The train accuracy was above 90% but the test accuracy was only about 72%.

**2.** Yes. L=16 was not trainable for both values of K and L=8 was not trainable for K=64. In these runs the accuracy stayed near 10% and the loss stayed at about 2.303. This is $\ln(10)$ which is the loss of a random guess between 10 classes.
The cause is probably vanishing gradients. In backprop the gradient is multiplied by a term from each layer. When these terms are small the gradient gets smaller with every layer and almost nothing reaches the first layers. We checked the gradient of the first conv layer before training with K=32. It was about $2 \cdot 10^{-2}$ for L=2 and only about $5 \cdot 10^{-8}$ for L=16. The signal also gets weak in the forward pass so the deep network gives almost the same output for every image.

Two things that we think can help:

1. **Skip connections** (resiuals). The gradient gets a short path around the conv layers so it can reach the first layers.
2. **Batch normalization** after the conv layers. It keeps the values of each layer in a normal range so the signal and the gradient do not shrink so fast.
"""

part5_q2 = r"""
**Your answer:**

we got :

| | K=32 | K=64 | K=128 |
|---|---|---|---|
| L=2 | 71.9% | 72.8% | 70.3% |
| L=4 | 71.8% | 71.8% | 74.5% |
| L=8 | 64.3% | 10.2% | 10.2% |

We can see that for both L=2 and L=4 the results almost do not improve when we increase K. The only small gain is for L=4 with K=128 (74.5%).

Interestingly we can see that for L=8 only K=32 was able to train. With K=64 and K=128 the accuracy stayed near 10% which is like a random guess. So more filters did not help the deep network. We think this is because K makes each layer wider but the gradient still has to pass through the same number of layers (width doesnt solve the problem).

**Compared to experiment 1.1:** There we changed the depth and here we changed the number of filters. The depth had a much bigger effect. Going from L=4 to L=8 lowered the accuracy by about 8% for K=32 and made the training fail for K=64. Changing K for L=2 and L=4 changed the accuracy by less than 3%. In both experiments the small depths (L=2 and L=4) worked best.
"""

part5_q3 = r"""
**Your answer:**

we got :

| K=64-128-256 | L=2 | L=3 | L=4 |
|---|---|---|---|
| number of conv layers | 6 | 9 | 12 |
| best test accuracy | 77.5% | 72.3% | 10.2% |

We can see that the results get worse when we increase L.

The best was L=2 with 77.5% which is better than all the runs in experiments 1.1 and 1.2. We think this is because the number of filters grows along the network. The first layers learn simple features like edges and the deeper layers have more filters to combine them into more complex features. Here we also used 3 poolings and not 2 so this may also be part of the reason.

L=3 was able to train but it learned slower and got a lower accuracy. L=4 did not train at all and stayed near 10% like a random guess. We think this is again because of vanishing gradients like in experiment 1.1 since it has 12 conv layers and no skip connections. So growing the number of filters can improve the accuracy but it does not solve the problem of depth.
"""

part5_q4 = r"""
**Your answer:**

we got :

| K=32 | L=8 | L=16 | L=32 |
|---|---|---|---|
| ResNet (1.4) | 76.8% | 76.0% | 73.3% |
| CNN (1.1) | 63.8% | 10.2% | - |

| K=64-128-256 | L=2 | L=4 | L=8 |
|---|---|---|---|
| ResNet (1.4) | 78.0% | 77.9% | 72.3% |
| CNN (1.3) | 77.5% | 10.2% | - |

We can see that all the ResNet runs were able to train even with 32 conv layers. We think this is because the skip connections give the gradient a short path to the first layers so it does not vanish like in the regular CNN.

**Compared to experiment 1.1:** With K=32 and L=16 the CNN did not train at all and the ResNet got 76.0%. For L=8 the ResNet was also better by 13%. Here the ResNet used 4 poolings and the CNN used 2 so the skip connections are not the only difference.

**Compared to experiment 1.3:** For L=2 the results are almost the same (78.0% and 77.5%). For L=4 the CNN failed and the ResNet got 77.9%. So the skip connections help mostly when the network is deep.

More depth still did not improve the accuracy. The deepest ResNets learned slower and got lower results. For L=32 the accuracy was still going up when we stopped after 40 epochs so more training may help.
"""

part5_q5 = r"""
**Your answer:**

In YourCNN we added the 2 improvements that we mentioned before in question 1 which are skip connections and batch normalization. We put a skip connection every 3 conv layers so the skips stay short also in a deep network and batch normalization after every conv layer. We also added dropout and at the end we used average pooling before the MLP so it has fewer parameters.

We also changed the training. We used random crops and flips of the train images and SGD with a learning rate that goes up and then down. We trained for 60 epochs on all the train images. We chose these settings on 5000 images from the train set and not on the test set.

we got :

| K=32-64-128 | L=3 | L=6 | L=9 | L=12 |
|---|---|---|---|---|
| number of conv layers | 9 | 18 | 27 | 36 |
| test accuracy | 93.0% | 93.5% | 94.2% | 93.9% |

We can see that all the depths were able to train even with 36 conv layers. In experiment 1 the best result was 78.0% and the CNN failed in some runs with 8 layers and in all runs with 12 layers or more. When we trained YourCNN with the settings of experiment 1 it got 87.0%. So the network helped and the better training helped too.
"""


# ==============
