"""MiniVLA for the real Panda: one RealSense colour image + instruction + robot state -> action.

camera image (S x S RGB) -> CNN encoder (FiLM by language) --+
instruction -> word embedding + GRU ------------------------+--> MLP --> (dx, dy, dz, gripper)
robot state (x, y, z, gripper width) -> MLP ----------------+
"""
import re, torch, torch.nn as nn, torch.nn.functional as F

PAD, UNK = 0, 1


class Tokenizer:
    def __init__(self, sentences=()):
        words = sorted({w for s in sentences for w in self.split(s)})
        self.vocab = {"<pad>": PAD, "<unk>": UNK, **{w: i + 2 for i, w in enumerate(words)}}

    @staticmethod
    def split(s):
        return re.findall(r"[a-z]+", s.lower())

    def __call__(self, s, max_len=8):
        ids = [self.vocab.get(w, UNK) for w in self.split(s)][:max_len]
        return ids + [PAD] * (max_len - len(ids))


class FiLM(nn.Module):
    def __init__(self, lang_dim, channels):
        super().__init__()
        self.lin = nn.Linear(lang_dim, 2 * channels)

    def forward(self, x, lang):
        g, b = self.lin(lang).chunk(2, dim=1)
        return x * (1 + g[:, :, None, None]) + b[:, :, None, None]


class VisionEncoder(nn.Module):
    def __init__(self, lang_dim, size, out_dim=128):
        super().__init__()
        blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, stride=2, padding=1), nn.GroupNorm(8, o), nn.ReLU())
        self.b1, self.b2, self.b3 = blk(5, 32), blk(32, 64), blk(64, 64)
        self.f2, self.f3 = FiLM(lang_dim, 64), FiLM(lang_dim, 64)
        n = 64 * ((size + 7) // 8) ** 2
        self.fc = nn.Linear(n, out_dim)

    def forward(self, img, lang):
        B, _, H, W = img.shape
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
        coords = torch.stack([xx, yy]).expand(B, 2, H, W).to(img)
        x = self.b1(torch.cat([img - 0.5, coords], 1))
        x = self.f2(self.b2(x), lang)
        x = self.f3(self.b3(x), lang)
        return F.relu(self.fc(x.flatten(1)))


class MiniVLA(nn.Module):
    def __init__(self, vocab_size, image_size=64, use_language=True):
        super().__init__()
        self.use_language = use_language
        self.emb = nn.Embedding(vocab_size, 32, padding_idx=PAD)
        self.gru = nn.GRU(32, 64, batch_first=True)
        self.vision = VisionEncoder(64, image_size)
        self.state = nn.Sequential(nn.Linear(4, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(128 + 64 + 32, 256), nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 4))

    def encode_text(self, tokens):
        lengths = (tokens != PAD).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(tokens), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return h[-1]

    def forward(self, img, tokens, state):
        l = self.encode_text(tokens)
        if not self.use_language:
            l = torch.zeros_like(l)
        z = torch.cat([self.vision(img, l), l, self.state(state)], 1)
        out = self.head(z)
        return torch.tanh(out[:, :3]), out[:, 3]      # movement in [-1, 1] x max_step, gripper logit


def load_policy(path):
    ck = torch.load(path, map_location="cpu")
    tok = Tokenizer(); tok.vocab = ck["vocab"]
    m = MiniVLA(len(tok.vocab), ck["image_size"], ck.get("use_language", True))
    m.load_state_dict(ck["model"]); m.eval()
    return m, tok, ck
