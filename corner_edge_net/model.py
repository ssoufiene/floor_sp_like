import math
import torch
import torch.nn as nn
import torch.utils.model_zoo as model_zoo

BatchNorm = nn.BatchNorm2d


def conv3x3(in_planes, out_planes, stride=1, padding=1, dilation=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=padding, bias=False, dilation=dilation)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None,
                 dilation=(1, 1), residual=True):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride,
                             padding=dilation[0], dilation=dilation[0])
        self.bn1 = BatchNorm(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes,
                             padding=dilation[1], dilation=dilation[1])
        self.bn2 = BatchNorm(planes)
        self.downsample = downsample
        self.stride = stride
        self.residual = residual

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)
        if self.residual:
            out += residual
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None,
                 dilation=(1, 1), residual=True):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = BatchNorm(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=dilation[1], bias=False,
                               dilation=dilation[1])
        self.bn2 = BatchNorm(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = BatchNorm(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class DRN(nn.Module):

    def __init__(self, block, layers, num_classes=1000,
                 channels=(16, 32, 64, 128, 256, 512, 512, 512),
                 out_map=False, out_middle=False, pool_size=28, arch='D'):
        super(DRN, self).__init__()
        self.inplanes = channels[0]
        self.out_map = out_map
        self.out_dim = channels[-1]
        self.out_middle = out_middle
        self.arch = arch

        if arch == 'D':
            self.layer0 = nn.Sequential(
                nn.Conv2d(3, channels[0], kernel_size=7, stride=1, padding=3,
                          bias=False),
                BatchNorm(channels[0]),
                nn.ReLU(inplace=True)
            )

            self.layer1 = self._make_conv_layers(
                channels[0], layers[0], stride=1)
            self.layer2 = self._make_conv_layers(
                channels[1], layers[1], stride=2)

        self.layer3 = self._make_layer(block, channels[2], layers[2], stride=2)
        self.layer4 = self._make_layer(block, channels[3], layers[3], stride=2)
        self.layer5 = self._make_layer(block, channels[4], layers[4],
                                       dilation=2, new_level=False)
        self.layer6 = None if layers[5] == 0 else \
            self._make_layer(block, channels[5], layers[5], dilation=4,
                             new_level=False)

        if arch == 'C':
            self.layer7 = None if layers[6] == 0 else \
                self._make_layer(BasicBlock, channels[6], layers[6], dilation=2,
                                 new_level=False, residual=False)
            self.layer8 = None if layers[7] == 0 else \
                self._make_layer(BasicBlock, channels[7], layers[7], dilation=1,
                                 new_level=False, residual=False)
        elif arch == 'D':
            self.layer7 = None if layers[6] == 0 else \
                self._make_conv_layers(channels[6], layers[6], dilation=2)
            self.layer8 = None if layers[7] == 0 else \
                self._make_conv_layers(channels[7], layers[7], dilation=1)

        if num_classes > 0:
            self.avgpool = nn.AvgPool2d(pool_size)
            self.fc = nn.Conv2d(self.out_dim, num_classes, kernel_size=1,
                                stride=1, padding=0, bias=True)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, BatchNorm):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1, dilation=1,
                    new_level=True, residual=True):
        assert dilation == 1 or dilation % 2 == 0
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                BatchNorm(planes * block.expansion),
            )

        layers = list()
        layers.append(block(
            self.inplanes, planes, stride, downsample,
            dilation=(1, 1) if dilation == 1 else (
                dilation // 2 if new_level else dilation, dilation),
            residual=residual))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, residual=residual,
                                dilation=(dilation, dilation)))

        return nn.Sequential(*layers)

    def _make_conv_layers(self, channels, convs, stride=1, dilation=1):
        modules = []
        for i in range(convs):
            modules.extend([
                nn.Conv2d(self.inplanes, channels, kernel_size=3,
                          stride=stride if i == 0 else 1,
                          padding=dilation, bias=False, dilation=dilation),
                BatchNorm(channels),
                nn.ReLU(inplace=True)])
            self.inplanes = channels
        return nn.Sequential(*modules)

    def forward(self, x):
        y = list()

        if self.arch == 'D':
            x = self.layer0(x)

        x = self.layer1(x)
        y.append(x)
        x = self.layer2(x)
        y.append(x)

        x = self.layer3(x)
        y.append(x)

        x = self.layer4(x)
        y.append(x)

        x = self.layer5(x)
        y.append(x)

        if self.layer6 is not None:
            x = self.layer6(x)
            y.append(x)

        if self.layer7 is not None:
            x = self.layer7(x)
            y.append(x)

        if self.layer8 is not None:
            x = self.layer8(x)
            y.append(x)

        if self.out_map:
            x = self.fc(x)
        else:
            x = self.avgpool(x)
            x = self.fc(x)
            x = x.view(x.size(0), -1)

        if self.out_middle:
            return x, y
        else:
            return x


def drn_d_22(pretrained=False, **kwargs):
    model = DRN(BasicBlock, [1, 1, 2, 2, 2, 2, 1, 1], arch='D', **kwargs)
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls['drn-d-22']))
    return model


class CornerEdgeNet(nn.Module):
    """
    A two-head network which predicts both corner and edge maps with high-level feature sharing.
    """
    def __init__(self, num_input_channel, base_pretrained, bin_size, im_size):
        super(CornerEdgeNet, self).__init__()
        drn_22 = drn_d_22(pretrained=base_pretrained)
        base_modules = list(drn_22.children())

        base_modules[0][0] = nn.Conv2d(num_input_channel, 16, kernel_size=(7, 7), padding=(3, 3),
                                       bias=False)
        drn_encoder = nn.Sequential(*base_modules[:-2])

        self.encoder = drn_encoder
        self.encoder_out_dim = 512

        self.out_channels = bin_size + 1
        self.decoder_base = ResidualModule(modeltype='decoder', indim=self.encoder_out_dim,
                                      hiddim=self.encoder_out_dim // 2, outdim=self.encoder_out_dim // 4, nlayers=1,
                                      nres=2, ifgate=False, nonlinear='relu')
        self.decode_edge = ResidualModule(modeltype='decoder', indim=self.encoder_out_dim // 4,
                                      hiddim=self.encoder_out_dim // 8, outdim=self.encoder_out_dim // 16, nlayers=1,
                                      nres=1, ifgate=False, nonlinear='relu')
        self.decode_corner = ResidualModule(modeltype='decoder', indim=self.encoder_out_dim // 4,
                                          hiddim=self.encoder_out_dim // 8, outdim=self.encoder_out_dim // 16, nlayers=1,
                                          nres=1, ifgate=False, nonlinear='relu')

        self.final_layer_edge = nn.Conv2d(self.encoder_out_dim // 16, self.out_channels, kernel_size=(1, 1))
        self.final_layer_coorner = nn.Conv2d(self.encoder_out_dim // 16, self.out_channels, kernel_size=(1, 1))
        self.sigmoid = nn.Sigmoid()
        self.im_size = im_size

    def forward(self, img):
        encoding = self.encoder(img)
        shared_feature = self.decoder_base(encoding)
        feature_edge = self.decode_edge(shared_feature)
        feature_corner = self.decode_corner(shared_feature)
        edge_pred_logits = self.final_layer_edge(feature_edge)
        edge_pred = self.sigmoid(edge_pred_logits)
        corner_pred_logits = self.final_layer_coorner(feature_corner)
        corner_pred = self.sigmoid(corner_pred_logits)
        return corner_pred_logits, edge_pred_logits, edge_pred, corner_pred


class ResidualModule(nn.Module):
    def __init__(self, modeltype, indim, hiddim, outdim, nlayers, nres, ifgate=False, nonlinear='elu'):
        super(ResidualModule, self).__init__()
        if ifgate:
            print('Using gated version.')
        if modeltype == 'encoder':
            self.model = self.encoder(indim, hiddim, outdim, nlayers, nres, ifgate, nonlinear)
        elif modeltype == 'decoder':
            self.model = self.decoder(indim, hiddim, outdim, nlayers, nres, ifgate, nonlinear)
        elif modeltype == 'plain':
            self.model = self.plain(indim, hiddim, outdim, nlayers, nres, ifgate, nonlinear)
        else:
            raise ('Uknown model type.')

    def encoder(self, indim, hiddim, outdim, nlayers, nres, ifgate, nonlinear):
        layers = []
        layers.append(ResidualBlock(None, nonlinear, ifgate, indim, hiddim))

        for i in range(0, nres):
            for j in range(0, nlayers):
                layers.append(ResidualBlock(None, nonlinear, ifgate, hiddim, hiddim))
            layers.append(ResidualBlock('down', nonlinear, ifgate, hiddim, hiddim))

        layers.append(ResidualBlock(None, nonlinear, ifgate, hiddim, outdim))

        return nn.Sequential(*layers)

    def decoder(self, indim, hiddim, outdim, nlayers, nres, ifgate, nonlinear):
        layers = []
        layers.append(ResidualBlock(None, nonlinear, ifgate, indim, hiddim))

        for i in range(0, nres):
            for j in range(0, nlayers):
                layers.append(ResidualBlock(None, nonlinear, ifgate, hiddim, hiddim))
            layers.append(ResidualBlock('up', nonlinear, ifgate, hiddim, hiddim))

        layers.append(ResidualBlock(None, nonlinear, ifgate, hiddim, outdim))

        return nn.Sequential(*layers)

    def plain(self, indim, hiddim, outdim, nlayers, nres, ifgate, nonlinear):
        layers = []
        layers.append(ResidualBlock(None, nonlinear, ifgate, indim, hiddim))

        for i in range(0, nres):
            for j in range(0, nlayers):
                layers.append(ResidualBlock(None, nonlinear, ifgate, hiddim, hiddim))

        layers.append(ResidualBlock(None, nonlinear, ifgate, hiddim, outdim))

        return nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class ResidualBlock(nn.Module):
    def __init__(self, resample, nonlinear, ifgate, indim, outdim):
        super(ResidualBlock, self).__init__()

        self.ifgate = ifgate
        self.indim = indim
        self.outdim = outdim
        self.resample = resample

        if resample == 'down':
            convtype = 'sconv_d'
        elif resample == 'up':
            convtype = 'upconv'
        elif resample == None:
            convtype = 'sconv'

        self.shortflag = False
        if not (indim == outdim and resample == None):
            self.shortcut = self.conv(convtype, indim, outdim)
            self.shortflag = True

        if ifgate:
            self.conv1 = nn.Conv2d(indim, outdim, 3, 1, 1)
            self.conv2 = nn.Conv2d(indim, outdim, 3, 1, 1)
            self.c = nn.Sigmoid()
            self.g = nn.Tanh()
            self.conv3 = self.conv(convtype, outdim, outdim)
            self.act = self.nonlinear(nonlinear)
        else:
            self.resblock = nn.Sequential(
                self.conv('sconv', indim, outdim),
                nn.BatchNorm2d(outdim),
                self.nonlinear(nonlinear),
                self.conv(convtype, outdim, outdim),
                nn.BatchNorm2d(outdim),
                self.nonlinear(nonlinear)
            )

    def conv(self, name, indim, outdim):
        if name == 'sconv_d':
                return nn.Conv2d(indim, outdim, 4, 2, 1)
        elif name == 'sconv':
                return nn.Conv2d(indim, outdim, 3, 1, 1)
        elif name == 'upconv':
                return nn.ConvTranspose2d(indim, outdim, 4, 2, 1)
        else:
            raise ("Unknown convolution type")

    def nonlinear(self, name):
        if name == 'elu':
            return nn.ELU(1, True)
        elif name == 'relu':
            return nn.ReLU(True)

    def forward(self, x):
        if self.ifgate:
            conv1 = self.conv1(x)
            conv2 = self.conv2(x)
            c = self.c(conv1)
            g = self.g(conv2)
            gated = c * g
            conv3 = self.conv3(gated)
            res = self.act(conv3)
            if not (self.indim == self.outdim and self.resample == None):
                out = self.shortcut(x) + res
            else:
                out = x + res
        else:
            if self.shortflag:
                out = self.shortcut(x) + self.resblock(x)
            else:
                out = x + self.resblock(x)

        return out