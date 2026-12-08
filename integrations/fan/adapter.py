# MIT License
#
# Copyright (c) 2019 DebinMeng19-OpenSourceLibrary
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""FAN adapter (API 3) based on Emotion-FAN, https://github.com/Open-Debin/Emotion-FAN.

Based on revision 874e871999a2002cd5dd9dffff2c4400c2e1805b. The relation attention
follows Eq. 4 of the paper.
"""
import hashlib
import json
import math
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch import nn

FERPLUS_SHA256 = '4c00659f8c23057b44b8f54b0e7e914af11e79230ee5a7e250c696efe714bb8c'


class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        return self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x))))) + residual)


def weighted_relation(features, alpha, beta, mask):
    """features [B,T,2D], weights [B,T,1]; no padding contribution."""
    weights = alpha * beta * mask.unsqueeze(-1)
    den = weights.sum(1)
    if torch.any(den <= 0):
        raise ValueError('Empty or numerically zero attention')
    return (features * weights).sum(1) / den


class FAN(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        for i, planes in enumerate([64, 128, 256, 512], 1):
            setattr(self, 'layer' + str(i), self._layer(planes, 1 if i == 1 else 2))
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(.5)
        self.dropout2 = nn.Dropout(.6)
        self.alpha = nn.Sequential(nn.Linear(512, 1), nn.Sigmoid())
        self.beta = nn.Sequential(nn.Linear(1024, 1), nn.Sigmoid())
        self.pred_fc1 = nn.Linear(512, num_classes)
        self.pred_fc2 = nn.Linear(1024, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                nn.init.normal_(m.weight, 0, math.sqrt(2 / fan_out))
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _layer(self, planes, stride):
        down = None
        if stride != 1 or self.inplanes != planes:
            down = nn.Sequential(nn.Conv2d(self.inplanes, planes, 1, stride, bias=False), nn.BatchNorm2d(planes))
        blocks = [BasicBlock(self.inplanes, planes, stride, down), BasicBlock(planes, planes)]
        self.inplanes = planes
        return nn.Sequential(*blocks)

    def encode(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        for i in range(1, 5):
            x = getattr(self, 'layer' + str(i))(x)
        return self.avgpool(x).flatten(1)

    def aggregate(self, f, mask=None, alpha=None):
        if f.ndim != 3 or f.shape[-1] != 512:
            raise ValueError('Expected B,T,512')
        if not torch.isfinite(f).all():
            raise ValueError('Nonfinite features')
        if mask is None:
            mask = torch.ones(f.shape[:2], device=f.device, dtype=torch.bool)
        if mask.shape != f.shape[:2] or torch.any(mask.sum(1) == 0):
            raise ValueError('Empty mask')
        a = self.alpha(self.dropout(f)) if alpha is None else alpha
        a = a * mask.unsqueeze(-1)
        if torch.any(a.sum(1) <= 0):
            raise ValueError('Zero alpha')
        g = (f * a).sum(1) / a.sum(1)
        h = torch.cat([f, g[:, None, :].expand_as(f)], dim=-1)
        b = self.beta(self.dropout(h))
        return self.pred_fc2(self.dropout2(weighted_relation(h, a, b, mask)))

    def forward(self, x):
        # Frame-major encoding preserves upstream training BatchNorm behaviour.
        if x.ndim != 5 or x.shape[1:] != (3, 3, 224, 224):
            raise ValueError('Training expects B,T=3,C=3,H=W=224')
        ff = []
        aa = []
        for t in range(3):
            f = self.encode(x[:, t])
            ff.append(f)
            aa.append(self.alpha(self.dropout(f)))
        return self.aggregate(torch.stack(ff, 1), alpha=torch.stack(aa, 1))

    @torch.inference_mode()
    def predict_frames(self, frames):
        if self.training:
            raise ValueError('Call eval() before inference')
        ff = []
        for frame in frames:
            if frame.shape != (3, 224, 224):
                raise ValueError('Expected RGB face tensor 3,224,224')
            ff.append(self.encode(frame.unsqueeze(0)))
        if not ff:
            raise ValueError('No usable faces')
        return self.aggregate(torch.cat(ff, 0).unsqueeze(0)).softmax(-1)[0]


def load_ferplus_backbone(model, path, expected_sha256):
    if sha256_file(path) != expected_sha256:
        raise ValueError('Checkpoint SHA256 mismatch')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint.get('state_dict', checkpoint)
    normalized = {k.removeprefix('module.'): v for k, v in state.items()}
    backbone = {k for k in model.state_dict() if k.startswith(('conv1.', 'bn1.', 'layer'))}
    missing = {k for k in backbone if k not in normalized and not k.endswith('num_batches_tracked')}
    extra = set(normalized) - backbone - {'fc.weight', 'fc.bias'}
    if missing or extra:
        raise ValueError(f'Unexpected checkpoint keys: missing={missing}, extra={extra}')
    target = model.state_dict()
    for k in backbone & normalized.keys():
        if target[k].shape != normalized[k].shape:
            raise ValueError('Checkpoint shape: ' + k)
        if not torch.isfinite(normalized[k]).all():
            raise ValueError('Nonfinite checkpoint')
        target[k] = normalized[k]
    model.load_state_dict(target, strict=True)
    return {'sha256': expected_sha256, 'loaded_backbone_keys': len(backbone & normalized.keys())}


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(65536), b''):
            h.update(block)
    return h.hexdigest()


def sample_triples(count, rng):
    if count < 1:
        raise ValueError('No usable faces')
    if count <= 3:
        return [(i, rng.randrange(count), rng.randrange(count)) for i in range(count)]
    n = count // 3
    return [(rng.randint(0, n), rng.randint(n, 2 * n), rng.randint(2 * n, count - 1)) for _ in range(count)]


def tensor(path):
    with Image.open(path) as image:
        if image.mode != 'RGB':
            raise ValueError('Expected RGB JPEG')
        if image.size != (224, 224):
            image = image.resize((224, 224), Image.Resampling.BILINEAR)
        array = np.asarray(image).copy()
    return torch.from_numpy(array).permute(2, 0, 1).float() / 255.


def frame_paths(descriptor):
    index_path = Path(descriptor['index_path'])
    if sha256_file(index_path) != descriptor['index_sha256']:
        raise ValueError('Changed frame index')
    frames = json.loads(index_path.read_text())['frames']
    root = Path(descriptor['cache_root']).resolve()
    result = []
    for frame in frames:
        if frame['status'] != 'ok':
            continue
        data = frame['output']
        path = (root / data['path']).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError('Frame outside cache')
        result.append((path, data['sha256']))
    if len(result) != descriptor['frames']:
        raise ValueError('Frame count mismatch')
    return result


def checked_tensor(record):
    path, expected = record
    if sha256_file(path) != expected:
        raise ValueError('Changed frame')
    return tensor(path)


def hash_state(value):
    h = hashlib.sha256()

    def visit(x):
        if isinstance(x, torch.Tensor):
            a = x.detach().cpu().contiguous()
            h.update(str((a.dtype, tuple(a.shape))).encode())
            h.update(a.numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=lambda k: (type(k).__name__, repr(k))):
                visit(k)
                visit(x[k])
        elif isinstance(x, (tuple, list)):
            h.update(type(x).__name__.encode())
            h.update(str(len(x)).encode())
            for item in x:
                visit(item)
        else:
            h.update((type(x).__name__ + ':' + repr(x) + ';').encode())
    visit(value)
    return h.hexdigest()


class FANAdapter:
    api_version = 3

    def __init__(self, *, config, classes, seed, assets):
        required = {'device', 'batch_size', 'diagnostic_updates'}
        if set(config) != required:
            raise ValueError('Expected device, batch_size, diagnostic_updates')
        device = config['device']
        batch = config['batch_size']
        diagnostic = config['diagnostic_updates']
        if device not in ('cpu', 'cuda') or type(batch) is not int or batch < 1:
            raise ValueError('Invalid device or batch')
        if diagnostic is not None and (type(diagnostic) is not int or not 1 <= diagnostic <= 5):
            raise ValueError('Diagnostic updates must be 1..5 or null')
        if diagnostic is None and (device != 'cuda' or batch != 48):
            raise ValueError('Benchmark recipe requires CUDA, batch 48')
        if set(assets) != {'ferplus'}:
            raise ValueError('FERplus backbone asset required')
        if device == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA required')
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.seed = seed
        self.batch = batch
        self.diagnostic = diagnostic
        self.epoch = 0
        self.device = torch.device(device)
        self.classes = list(classes)
        self.model = FAN(num_classes=len(classes))
        self.loading = load_ferplus_backbone(self.model, assets['ferplus'], FERPLUS_SHA256)
        self.model.to(self.device)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=4e-6,
                                         momentum=.9, weight_decay=1e-4, foreach=False)
        self.model.eval()

    def train_epoch(self, samples, *, epoch):
        if epoch != self.epoch + 1:
            raise ValueError('Nonsequential epoch')
        rows = sorted(samples, key=lambda r: r['id'])
        frames = {r['id']: frame_paths(r['input']) for r in rows}
        rng = random.Random(self.seed)
        triples = []
        for row in rows:
            for indices in sample_triples(len(frames[row['id']]), rng):
                triples.append((row['id'], row['label'], indices))
        order = torch.randperm(len(triples), generator=torch.Generator().manual_seed(self.seed + epoch - 1)).tolist()
        if self.diagnostic is not None:
            count = self.batch * self.diagnostic
            order = (order * ((count + len(order) - 1) // len(order)))[:count]
        if len(order) < self.batch:
            raise ValueError('Not enough triples for one complete batch')
        self.model.train()
        for group in self.optimizer.param_groups:
            group['lr'] = 4e-6 * .2 ** ((epoch - 1) // 60)
        for start in range(0, len(order) - self.batch + 1, self.batch):
            images = []
            labels = []
            for i in order[start:start + self.batch]:
                ident, label, indices = triples[i]
                flip = random.Random(f'{self.seed}:{epoch - 1}:{i}')
                group = []
                for index in indices:
                    x = checked_tensor(frames[ident][index])
                    group.append(x.flip(-1) if flip.random() < .5 else x)
                images.append(torch.stack(group))
                labels.append(label)
            x = torch.stack(images).to(self.device)
            y = torch.tensor(labels, device=self.device)
            self.optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(self.model(x), y)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):
                raise ValueError('Nonfinite gradient')
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        self.epoch = epoch
        self.model.eval()
        used = order[:len(order) // self.batch * self.batch]
        return dict(schema='ferrep.workload.v1', optimizer_updates=len(used) // self.batch, input_presentations=len(used),
                    sample_unit='three-frame-triple', unique_training_clips=len({triples[i][0] for i in used}),
                    dropped_presentations=len(order) - len(used), microbatch=self.batch, accumulation=1, precision='FP32',
                    sampler_complete=self.diagnostic is None)

    def synchronize(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def predict(self, samples):
        self.model.eval()
        result = []
        for row in samples:
            probability = self.model.predict_frames(checked_tensor(f).to(self.device)
                                                    for f in frame_paths(row['input']))
            result.append(dict(id=row['id'], probabilities=probability.cpu().tolist()))
        return result

    def _state(self):
        npstate = np.random.get_state()
        return dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), epoch=self.epoch,
                    seed=self.seed, classes=self.classes, batch=self.batch, diagnostic_updates=self.diagnostic,
                    python_rng=random.getstate(),
                    numpy_rng=[npstate[0], npstate[1].tolist(), int(npstate[2]), int(npstate[3]), float(npstate[4])],
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else [],
                    torch_version=str(torch.__version__), training=self.model.training)

    def save_state(self, path):
        torch.save(self._state(), path)

    def load_state(self, path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        saved = [state[k] for k in ('seed', 'classes', 'batch', 'diagnostic_updates', 'torch_version')]
        if saved != [self.seed, self.classes, self.batch, self.diagnostic, str(torch.__version__)]:
            raise ValueError('Checkpoint configuration/environment mismatch')
        self.model.load_state_dict(state['model'], strict=True)
        self.optimizer.load_state_dict(state['optimizer'])
        self.epoch = state['epoch']
        self.model.train(state['training'])
        random.setstate(state['python_rng'])
        n = state['numpy_rng']
        np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
        torch.set_rng_state(state['torch_rng'])
        if self.device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        elif state['cuda_rng']:
            raise ValueError('CUDA checkpoint on CPU is not exact resume')

    def state_fingerprint(self):
        return hash_state(self._state())
