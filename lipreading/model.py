from .vocab import VOCAB_SIZE


def build_model(vocab_size=VOCAB_SIZE, cnn_dropout=0.2, gru_dropout=0.3):
    import torch
    from torch import nn

    class LipNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv3d(1, 32, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2)),
                nn.BatchNorm3d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
                nn.Conv3d(32, 64, kernel_size=(3, 5, 5), stride=(1, 1, 1), padding=(1, 2, 2)),
                nn.BatchNorm3d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
                nn.Conv3d(64, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
                nn.BatchNorm3d(96),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            )
            self.gru = nn.GRU(
                input_size=96 * 3 * 6,
                hidden_size=256,
                num_layers=2,
                bidirectional=True,
                batch_first=True,
                dropout=gru_dropout,
            )
            self.cnn_dropout = cnn_dropout
            self.classifier = nn.Linear(512, vocab_size)

        def forward(self, inputs):
            features = inputs
            for index, layer in enumerate(self.features):
                features = layer(features)
                if index in (3, 7):
                    features = torch.nn.functional.dropout3d(features, self.cnn_dropout, self.training and self.cnn_dropout > 0)
            batch, channels, time, height, width = features.shape
            features = features.permute(0, 2, 1, 3, 4).reshape(batch, time, channels * height * width)
            outputs, _ = self.gru(features)
            return self.classifier(outputs)

    return LipNet()
