# Deep-Learning-P3


Open In Colab

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from PIL import Image
import copy
import os

# --- Konfigurasi ---
CONTENT_IMG_PATH = '/content/drive/MyDrive/Deep Learning Lanjut/Gambar/bunga.png'
STYLE_IMG_PATH   = '/content/drive/MyDrive/Deep Learning Lanjut/Gambar/batik.jpg'
OUTPUT_PATH      = '/content/drive/MyDrive/Deep Learning Lanjut/output_stylized.png'
IMAGE_SIZE       = 512  # ubah ke 256 jika GPU terbatas
NUM_STEPS        = 300
STYLE_WEIGHT     = 1e6
CONTENT_WEIGHT   = 1e0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Utils: load image dan preprocess ---
loader = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),  # scalability
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor()])

# normalisasi sesuai VGG pretrained (imagenet)
normalization_mean = torch.tensor([0.485, 0.456, 0.406]).to(DEVICE)
normalization_std = torch.tensor([0.229, 0.224, 0.225]).to(DEVICE)

unloader = transforms.ToPILImage()  # untuk konversi tensor -> PIL


def image_loader(image_path):
    image = Image.open(image_path).convert('RGB')
    image = loader(image).unsqueeze(0)  # batch dim
    return image.to(DEVICE, torch.float)


# --- Gram matrix untuk style loss ---
class GramMatrix(nn.Module):
    def forward(self, input):
        batch_size, feature_maps, h, w = input.size()
        features = input.view(batch_size * feature_maps, h * w)
        G = torch.mm(features, features.t())
        # normalisasi
        return G.div(batch_size * feature_maps * h * w)


# --- Content and Style Loss modules ---
class ContentLoss(nn.Module):
    def __init__(self, target, weight):
        super(ContentLoss, self).__init__()
        # "target" should be detached from the graph
        self.target = target.detach() * weight
        self.weight = weight
        self.loss = 0.0

    def forward(self, input):
        self.loss = nn.functional.mse_loss(input * self.weight, self.target)
        return input


class StyleLoss(nn.Module):
    def __init__(self, target_feature, weight):
        super(StyleLoss, self).__init__()
        self.weight = weight
        self.target = GramMatrix()(target_feature).detach() * weight
        self.loss = 0.0

    def forward(self, input):
        G = GramMatrix()(input)
        self.loss = nn.functional.mse_loss(G * self.weight, self.target)
        return input


# --- Normalization module untuk menyisipkan ke model ---
class Normalization(nn.Module):
    def __init__(self, mean, std):
        super(Normalization, self).__init__()
        # view agar broadcastable
        self.mean = torch.tensor(mean).view(-1, 1, 1)
        self.std = torch.tensor(std).view(-1, 1, 1)

    def forward(self, img):
        return (img - self.mean) / self.std


# --- Bangun model yang memasukkan loss modules di titik yang dipilih ---

def get_style_model_and_losses(cnn, normalization_mean, normalization_std,
                               style_img, content_img,
                               content_layers=['conv_4'],
                               style_layers=['conv_1', 'conv_2', 'conv_3', 'conv_4', 'conv_5']):

    cnn = copy.deepcopy(cnn)

    # normalization module
    normalization = Normalization(normalization_mean, normalization_std).to(DEVICE)

    content_losses = []
    style_losses = []

    # model sequential baru yang berisi module-module sampai layer tertentu
    model = nn.Sequential(normalization)

    i = 0  # counter conv layer
    for layer in cnn.children():
        if isinstance(layer, nn.Conv2d):
            i += 1
            name = f'conv_{i}'
        elif isinstance(layer, nn.ReLU):
            name = f'relu_{i}'
            # replace inplace relu dengan non-inplace
            layer = nn.ReLU(inplace=False)
        elif isinstance(layer, nn.MaxPool2d):
            name = f'pool_{i}'
        elif isinstance(layer, nn.BatchNorm2d):
            name = f'bn_{i}'
        else:
            name = f'layer_{i}'

        model.add_module(name, layer)

        if name in content_layers:
            # tambah content loss
            target = model(content_img).detach()
            content_loss = ContentLoss(target, CONTENT_WEIGHT)
            model.add_module(f"content_loss_{i}", content_loss)
            content_losses.append(content_loss)

        if name in style_layers:
            # tambah style loss
            target_feature = model(style_img).detach()
            style_loss = StyleLoss(target_feature, STYLE_WEIGHT)
            model.add_module(f"style_loss_{i}", style_loss)
            style_losses.append(style_loss)

    # trim model setelah layer terakhir yang relevan
    for j in range(len(model) - 1, -1, -1):
        if isinstance(model[j], ContentLoss) or isinstance(model[j], StyleLoss):
            break
    model = model[:(j + 1)]

    return model, style_losses, content_losses


# --- Main function untuk mengeksekusi style transfer ---

def run_style_transfer(cnn, normalization_mean, normalization_std,
                       content_img, style_img, input_img, num_steps=300,
                       style_weight=1e6, content_weight=1):
    print('Membangun model...')
    model, style_losses, content_losses = get_style_model_and_losses(cnn,
        normalization_mean, normalization_std, style_img, content_img)
    optimizer = optim.LBFGS([input_img.requires_grad_()])

    print('Mulai optimisasi...')

    run = [0]
    while run[0] <= num_steps:

        def closure():
            # LBFGS needs closure
            input_img.data.clamp_(0, 1)
            optimizer.zero_grad()
            model(input_img)
            style_score = 0.0
            content_score = 0.0

            for sl in style_losses:
                style_score += sl.loss
            for cl in content_losses:
                content_score += cl.loss

            style_score *= 1.0
            content_score *= 1.0

            loss = style_score + content_score
            loss.backward()

            if run[0] % 50 == 0:
                print(f"Step {run[0]}: Style Loss : {style_score.item():4f} Content Loss: {content_score.item():4f}")

            run[0] += 1
            return loss

        optimizer.step(closure)

    # final clamp and return
    input_img.data.clamp_(0, 1)

    return input_img


# --- Helper untuk menyimpan hasil ---

def save_tensor_as_image(tensor, path):
    image = tensor.cpu().clone()
    image = image.squeeze(0)
    image = unloader(image)
    image.save(path)


# --- Entry point ---
if __name__ == '__main__':
    # muat gambar
    content_img = image_loader(CONTENT_IMG_PATH)
    style_img = image_loader(STYLE_IMG_PATH)

    assert content_img.size() == style_img.size(), "Content and style images must be of the same size"

    # mulai dari salinan content sebagai input
    input_img = content_img.clone()

    # load pretrained VGG19
    cnn = models.vgg19(pretrained=True).features.to(DEVICE).eval()

    output = run_style_transfer(cnn, normalization_mean, normalization_std,
                                content_img, style_img, input_img,
                                num_steps=NUM_STEPS,
                                style_weight=STYLE_WEIGHT,
                                content_weight=CONTENT_WEIGHT)

    save_tensor_as_image(output, OUTPUT_PATH)
    print(f"Selesai. Hasil disimpan di: {OUTPUT_PATH}")
     

Membangun model...
Mulai optimisasi...
Step 0: Style Loss : 45211045888.000000 Content Loss: 0.000000

/tmp/ipython-input-2164702023.py:80: UserWarning: To copy construct from a tensor, it is recommended to use sourceTensor.detach().clone() or sourceTensor.detach().clone().requires_grad_(True), rather than torch.tensor(sourceTensor).
  self.mean = torch.tensor(mean).view(-1, 1, 1)
/tmp/ipython-input-2164702023.py:81: UserWarning: To copy construct from a tensor, it is recommended to use sourceTensor.detach().clone() or sourceTensor.detach().clone().requires_grad_(True), rather than torch.tensor(sourceTensor).
  self.std = torch.tensor(std).view(-1, 1, 1)

Step 50: Style Loss : 58645840658432.000000 Content Loss: 682.064575
Step 100: Style Loss : 43231018483712.000000 Content Loss: 623.019348
Step 150: Style Loss : 42130818990080.000000 Content Loss: 613.103455
Step 200: Style Loss : 1773105840128.000000 Content Loss: 161.603500
Step 250: Style Loss : 759641216.000000 Content Loss: 76.253212
Step 300: Style Loss : 169591680.000000 Content Loss: 76.193283
Selesai. Hasil disimpan di: /content/drive/MyDrive/Deep Learning Lanjut/output_stylized.png

