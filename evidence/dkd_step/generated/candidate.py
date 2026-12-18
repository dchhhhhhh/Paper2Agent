import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1,
                    stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class CIFARResNet(nn.Module):
    def __init__(self, blocks, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(
            3, 32, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(32, 64, blocks[0], stride=1)
        self.layer2 = self._make_layer(64, 128, blocks[1], stride=2)
        self.layer3 = self._make_layer(128, 256, blocks[2], stride=2)
        self.avgpool = nn.AvgPool2d(8)
        self.fc = nn.Linear(256, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode='fan_out', nonlinearity='relu'
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    @staticmethod
    def _make_layer(in_channels, out_channels, count, stride):
        layers = [BasicBlock(in_channels, out_channels, stride)]
        layers.extend(
            BasicBlock(out_channels, out_channels) for _ in range(1, count)
        )
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def build_teacher(num_classes=100):
    return CIFARResNet((5, 5, 5), num_classes)


def build_student(num_classes=100):
    return CIFARResNet((1, 1, 1), num_classes)


def dkd_components(student_logits, teacher_logits, labels, temperature):
    """Return (T^2 * TCKD, T^2 * NCKD), each averaged over the batch."""
    batch_size, num_classes = student_logits.shape
    device = student_logits.device
    target_idx = labels.to(device=device, dtype=torch.long).reshape(batch_size, 1)

    # Construct the C-1 non-target indices for each ground-truth label t.
    indices = torch.arange(num_classes - 1, device=device).unsqueeze(0)
    other_idx = indices + (indices >= target_idx).long()

    def log_distributions(logits):
        scaled = logits / temperature
        target = scaled.gather(1, target_idx)
        other = scaled.gather(1, other_idx)

        # TCKD: log probabilities of [p_t, sum_{i != t} p_i].
        # A shared shift preserves the binary distribution in log space.
        shift = other.amax(dim=1, keepdim=True)
        other_mass = torch.logsumexp(other - shift, dim=1, keepdim=True)
        binary_logits = torch.cat((target - shift, other_mass), dim=1)
        log_binary = F.log_softmax(binary_logits, dim=1)

        # NCKD: renormalize exclusively over the C-1 non-target classes.
        log_other = F.log_softmax(other, dim=1)
        return log_binary, log_other

    student_binary, student_other = log_distributions(student_logits)
    teacher_binary, teacher_other = log_distributions(teacher_logits.detach())

    # DKD components: T^2 * KL(teacher || student), summed over classes / B.
    scale = temperature ** 2
    tckd = F.kl_div(
        student_binary, teacher_binary, reduction='batchmean', log_target=True
    ) * scale
    nckd = F.kl_div(
        student_other, teacher_other, reduction='batchmean', log_target=True
    ) * scale
    return tckd, nckd
