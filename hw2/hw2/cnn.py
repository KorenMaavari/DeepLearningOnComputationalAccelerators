import torch
import torch.nn as nn
import itertools as it
from torch import Tensor
from typing import Sequence

from .mlp import MLP, ACTIVATIONS, ACTIVATION_DEFAULT_KWARGS

POOLINGS = {"avg": nn.AvgPool2d, "max": nn.MaxPool2d}


class CNN(nn.Module):
    """
    A simple convolutional neural network model based on PyTorch nn.Modules.

    Has a convolutional part at the beginning and an MLP at the end.
    The architecture is:
    [(CONV -> ACT)*P -> POOL]*(N/P) -> (FC -> ACT)*M -> FC
    """

    def __init__(
        self,
        in_size,
        out_classes: int,
        channels: Sequence[int],
        pool_every: int,
        hidden_dims: Sequence[int],
        conv_params: dict = {},
        activation_type: str = "relu",
        activation_params: dict = {},
        pooling_type: str = "max",
        pooling_params: dict = {},
    ):
        """
        :param in_size: Size of input images, e.g. (C,H,W).
        :param out_classes: Number of classes to output in the final layer.
        :param channels: A list of of length N containing the number of
            (output) channels in each conv layer.
        :param pool_every: P, the number of conv layers before each max-pool.
        :param hidden_dims: List of of length M containing hidden dimensions of
            each Linear layer (not including the output layer).
        :param conv_params: Parameters for convolution layers.
        :param activation_type: Type of activation function; supports either 'relu' or
            'lrelu' for leaky relu.
        :param activation_params: Parameters passed to activation function.
        :param pooling_type: Type of pooling to apply; supports 'max' for max-pooling or
            'avg' for average pooling.
        :param pooling_params: Parameters passed to pooling layer.
        """
        super().__init__()
        assert channels and hidden_dims

        self.in_size = in_size
        self.out_classes = out_classes
        self.channels = channels
        self.pool_every = pool_every
        self.hidden_dims = hidden_dims
        self.conv_params = conv_params
        self.activation_type = activation_type
        self.activation_params = activation_params
        self.pooling_type = pooling_type
        self.pooling_params = pooling_params

        if activation_type not in ACTIVATIONS or pooling_type not in POOLINGS:
            raise ValueError("Unsupported activation or pooling type")

        self.feature_extractor = self._make_feature_extractor()
        self.mlp = self._make_mlp()

    def _make_feature_extractor(self):
        in_channels, in_h, in_w, = tuple(self.in_size)

        layers = []
        # TODO: Create the feature extractor part of the model:
        #  [(CONV -> ACT)*P -> POOL]*(N/P)
        #  Apply activation function after each conv, using the activation type and
        #  parameters.
        #  Apply pooling to reduce dimensions after every P convolutions, using the
        #  pooling type and pooling parameters.
        #  Note: If N is not divisible by P, then N mod P additional
        #  CONV->ACTs should exist at the end, without a POOL after them.
        # ====== YOUR CODE: ======
        conv_params = dict(self.conv_params)
        if "kernel_size" not in conv_params:
            # default: 3x3 that keeps the size
            conv_params["kernel_size"] = 3
            conv_params["padding"] = 1

        prev_channels = in_channels
        for i in range(len(self.channels)):
            layers.append(nn.Conv2d(prev_channels, self.channels[i], **conv_params))
            layers.append(ACTIVATIONS[self.activation_type](**self.activation_params))
            prev_channels = self.channels[i]
            #pool after every P convs
            if (i + 1) % self.pool_every == 0:
                layers.append(POOLINGS[self.pooling_type](**self.pooling_params))

        # ========================
        seq = nn.Sequential(*layers)
        return seq

    def _n_features(self) -> int:
        """
        Calculates the number of extracted features going into the the classifier part.
        :return: Number of features.
        """
        # Make sure to not mess up the random state.
        rng_state = torch.get_rng_state()
        try:
            # ====== YOUR CODE: ======
            # pass a zero image through the conv part and count the outputs
            # (eval + no_grad so batchnorm/dropout dont change anything)
            self.feature_extractor.eval()
            with torch.no_grad():
                out = self.feature_extractor(torch.zeros(1, *self.in_size))
            self.feature_extractor.train()
            return out.numel()
            # ========================
        finally:
            torch.set_rng_state(rng_state)

    def _make_mlp(self):
        # TODO:
        #  - Create the MLP part of the model: (FC -> ACT)*M -> Linear
        #  - Use the the MLP implementation from Part 1.
        #  - The first Linear layer should have an input dim of equal to the number of
        #    convolutional features extracted by the convolutional layers.
        #  - The last Linear layer should have an output dim of out_classes.
        mlp: MLP = None
        # ====== YOUR CODE: ======
        nonlins = []
        for h in self.hidden_dims:
            nonlins.append(ACTIVATIONS[self.activation_type](**self.activation_params))
        nonlins.append("none")
        mlp = MLP(self._n_features(), [*self.hidden_dims, self.out_classes], nonlins)
        # ========================
        return mlp

    def forward(self, x: Tensor):
        # TODO: Implement the forward pass.
        #  Extract features from the input, run the classifier on them and
        #  return class scores.
        out: Tensor = None
        # ====== YOUR CODE: ======
        features = self.feature_extractor(x)
        features = features.reshape(features.shape[0], -1)
        out = self.mlp(features)
        # ========================
        return out


class ResidualBlock(nn.Module):
    """
    A general purpose residual block.
    """

    def __init__(
        self,
        in_channels: int,
        channels: Sequence[int],
        kernel_sizes: Sequence[int],
        batchnorm: bool = False,
        dropout: float = 0.0,
        activation_type: str = "relu",
        activation_params: dict = {},
        **kwargs,
    ):
        """
        :param in_channels: Number of input channels to the first convolution.
        :param channels: List of number of output channels for each
            convolution in the block. The length determines the number of
            convolutions.
        :param kernel_sizes: List of kernel sizes (spatial). Length should
            be the same as channels. Values should be odd numbers.
        :param batchnorm: True/False whether to apply BatchNorm between
            convolutions.
        :param dropout: Amount (p) of Dropout to apply between convolutions.
            Zero means don't apply dropout.
        :param activation_type: Type of activation function; supports either 'relu' or
            'lrelu' for leaky relu.
        :param activation_params: Parameters passed to activation function.
        """
        super().__init__()
        assert channels and kernel_sizes
        assert len(channels) == len(kernel_sizes)
        assert all(map(lambda x: x % 2 == 1, kernel_sizes))

        if activation_type not in ACTIVATIONS:
            raise ValueError("Unsupported activation type")

        self.main_path, self.shortcut_path = None, None

        # TODO: Implement a generic residual block.
        #  Use the given arguments to create two nn.Sequentials:
        #  - main_path, which should contain the convolution, dropout,
        #    batchnorm, relu sequences (in this order).
        #    Should end with a final conv as in the diagram.
        #  - shortcut_path which should represent the skip-connection and
        #    may contain a 1x1 conv.
        #  Notes:
        #  - Use convolutions which preserve the spatial extent of the input.
        #  - Use bias in the main_path conv layers, and no bias in the skips.
        #  - For simplicity of implementation, assume kernel sizes are odd.
        #  - Don't create layers which you don't use! This will prevent
        #    correct comparison in the test.
        # ====== YOUR CODE: ======
        main_layers = []
        prev_channels = in_channels
        for i in range(len(channels)):
            k = kernel_sizes[i]
            # padding k//2 keeps the size (k is odd)
            main_layers.append(nn.Conv2d(prev_channels, channels[i], kernel_size=k, padding=k // 2, bias=True))
            #no dropout/bn/relu after the last conv
            if i < len(channels) - 1:
                if dropout > 0:
                    main_layers.append(nn.Dropout2d(dropout))
                if batchnorm:
                    main_layers.append(nn.BatchNorm2d(channels[i]))
                main_layers.append(ACTIVATIONS[activation_type](**activation_params))
            prev_channels = channels[i]
        self.main_path = nn.Sequential(*main_layers)

        if in_channels != channels[-1]:
            # 1x1 conv to fix the number of channels
            self.shortcut_path = nn.Sequential(nn.Conv2d(in_channels, channels[-1], kernel_size=1, bias=False))
        else:
            self.shortcut_path = nn.Sequential()
        # ========================

    def forward(self, x: Tensor):
        # TODO: Implement the forward pass. Save the main and residual path to `out`.
        out: Tensor = None
        # ====== YOUR CODE: ======
        out = self.main_path(x) + self.shortcut_path(x)
        # ========================
        out = torch.relu(out)
        return out


class ResidualBottleneckBlock(ResidualBlock):
    """
    A residual bottleneck block.
    """

    def __init__(
        self,
        in_out_channels: int,
        inner_channels: Sequence[int],
        inner_kernel_sizes: Sequence[int],
        **kwargs,
    ):
        """
        :param in_out_channels: Number of input and output channels of the block.
            The first conv in this block will project from this number, and the
            last conv will project back to this number of channel.
        :param inner_channels: List of number of output channels for each internal
            convolution in the block (i.e. not the outer projections)
            The length determines the number of convolutions, excluding the
            block input and output convolutions.
            For example, if in_out_channels=10 and inner_channels=[5],
            the block will have three convolutions, with channels 10->5->10.
        :param inner_kernel_sizes: List of kernel sizes (spatial) for the internal
            convolutions in the block. Length should be the same as inner_channels.
            Values should be odd numbers.
        :param kwargs: Any additional arguments supported by ResidualBlock.
        """
        assert len(inner_channels) > 0
        assert len(inner_channels) == len(inner_kernel_sizes)

        # TODO:
        #  Initialize the base class in the right way to produce the bottleneck block
        #  architecture.
        # ====== YOUR CODE: ======
        # 1x1 down to inner_channels[0], the inner convs, then 1x1 back up to in_out_channels
        super().__init__(
            in_channels=in_out_channels,
            channels=[inner_channels[0]] + list(inner_channels) + [in_out_channels],
            kernel_sizes=[1] + list(inner_kernel_sizes) + [1],
            **kwargs,
        )
        # ========================


class ResNet(CNN):
    def __init__(
        self,
        in_size,
        out_classes,
        channels,
        pool_every,
        hidden_dims,
        batchnorm=False,
        dropout=0.0,
        bottleneck: bool = False,
        **kwargs,
    ):
        """
        See arguments of CNN & ResidualBlock.
        :param bottleneck: Whether to use a ResidualBottleneckBlock to group together
            pool_every convolutions, instead of a ResidualBlock.
        """
        self.batchnorm = batchnorm
        self.dropout = dropout
        self.bottleneck = bottleneck
        super().__init__(
            in_size, out_classes, channels, pool_every, hidden_dims, **kwargs
        )

    def _make_feature_extractor(self):
        in_channels, in_h, in_w, = tuple(self.in_size)

        layers = []
        # TODO: Create the feature extractor part of the model:
        #  [-> (CONV -> ACT)*P -> POOL]*(N/P)
        #   \------- SKIP ------/
        #  For the ResidualBlocks, use only dimension-preserving 3x3 convolutions.
        #  Apply Pooling to reduce dimensions after every P convolutions.
        #  Notes:
        #  - If N is not divisible by P, then N mod P additional
        #    CONV->ACT (with a skip over them) should exist at the end,
        #    without a POOL after them.
        #  - Use your own ResidualBlock implementation.
        #  - Use bottleneck blocks if requested and if the number of input and output
        #    channels match for each group of P convolutions.
        # ====== YOUR CODE: ======
        P = self.pool_every
        prev_channels = in_channels
        for start in range(0, len(self.channels), P):
            group = list(self.channels[start:start + P])
            if self.bottleneck and prev_channels == group[-1] and len(group) > 2:
                block = ResidualBottleneckBlock(
                    in_out_channels=prev_channels,
                    inner_channels=group[1:-1],
                    inner_kernel_sizes=[3] * len(group[1:-1]),
                    batchnorm=self.batchnorm,
                    dropout=self.dropout,
                    activation_type=self.activation_type,
                    activation_params=self.activation_params,
                )
            else:
                block = ResidualBlock(
                    in_channels=prev_channels,
                    channels=group,
                    kernel_sizes=[3] * len(group),
                    batchnorm=self.batchnorm,
                    dropout=self.dropout,
                    activation_type=self.activation_type,
                    activation_params=self.activation_params,
                )
            layers.append(block)
            prev_channels = group[-1]
            # pool only after a full group of P (not after the leftover convs)
            if len(group) == P:
                layers.append(POOLINGS[self.pooling_type](**self.pooling_params))
        # ========================
        seq = nn.Sequential(*layers)
        return seq


class YourBlock(nn.Module):
    """
    Residual block for YourCNN: (conv -> batchnorm -> activation) for each conv, where
    the last activation comes after adding the skip connection.
    """

    def __init__(self, in_channels, channels, dropout, activation_type, activation_params):
        super().__init__()
        layers = []
        prev_channels = in_channels
        for i, c in enumerate(channels):
            # no bias because batchnorm already has one
            layers.append(nn.Conv2d(prev_channels, c, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(c))
            if i < len(channels) - 1:
                layers.append(ACTIVATIONS[activation_type](**activation_params))
            prev_channels = c
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.main_path = nn.Sequential(*layers)

        if in_channels != channels[-1]:
            # 1x1 conv to fix the number of channels
            self.shortcut_path = nn.Sequential(
                nn.Conv2d(in_channels, channels[-1], kernel_size=1, bias=False),
                nn.BatchNorm2d(channels[-1]),
            )
        else:
            self.shortcut_path = nn.Sequential()
        self.activation = ACTIVATIONS[activation_type](**activation_params)

    def forward(self, x: Tensor):
        return self.activation(self.main_path(x) + self.shortcut_path(x))


class YourCNN(CNN):
    """
    Our custom network for experiment 2. Differences from ResNet above:
    - A skip connection every few convs (block_size) and not one skip per pool_every
      convs, so the skips stay short also when the network is deep.
    - Batchnorm after every conv.
    - Global average pooling before the MLP, so it has much fewer parameters.
    - Dropout inside the blocks and before the MLP.
    """

    def __init__(
        self,
        in_size,
        out_classes,
        channels,
        pool_every,
        hidden_dims,
        block_size: int = 3,
        dropout: float = 0.1,
        mlp_dropout: float = 0.2,
        pooling_params: dict = None,
        **kwargs,
    ):
        """
        See arguments of CNN.
        :param block_size: Max number of convs in each residual block.
        :param dropout: Dropout2d probability at the end of each residual block.
        :param mlp_dropout: Dropout probability before the MLP.
        """
        self.block_size = block_size
        self.dropout = dropout
        self.mlp_dropout = mlp_dropout
        if not pooling_params:
            pooling_params = dict(kernel_size=2)
        super().__init__(
            in_size, out_classes, channels, pool_every, hidden_dims,
            pooling_params=pooling_params, **kwargs
        )

    def _make_feature_extractor(self):
        layers = []
        prev_channels = self.in_size[0]
        P = self.pool_every
        for start in range(0, len(self.channels), P):
            group = list(self.channels[start:start + P])
            # split the P convs of the group into short residual blocks
            for i in range(0, len(group), self.block_size):
                block_channels = group[i:i + self.block_size]
                layers.append(
                    YourBlock(
                        prev_channels, block_channels, self.dropout,
                        self.activation_type, self.activation_params,
                    )
                )
                prev_channels = block_channels[-1]
            if len(group) == P:
                layers.append(POOLINGS[self.pooling_type](**self.pooling_params))

        layers.append(nn.AdaptiveAvgPool2d(1))
        if self.mlp_dropout > 0:
            layers.append(nn.Dropout(self.mlp_dropout))
        return nn.Sequential(*layers)
