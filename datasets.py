# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
import os
import json
import glob
import re
from PIL import Image
import torch
from torch.utils.data import Dataset

from torchvision import datasets, transforms
from torchvision.datasets.folder import ImageFolder, default_loader

from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data import create_transform


class FacialEmotionDataset(Dataset):
    """
    Dataset for facial emotion classification with RGB and thermal modalities.
    Supports three modalities: RGB only, thermal only, and combined RGB+thermal.
    
    Dataset structure:
    - Training/Validation: Use augmented data (RgbAug, ThermalAug)
    - Testing: Use original data (RGB, Thermal)
    - Image naming: T_<Emotion>_<ID>_IRIS_clahe.jpg
    """
    def __init__(self, root_dir, modality='combined', fusion_type='late', 
                 transform=None, target_transform=None, split='train'):
        """
        Args:
            root_dir (str): Root directory containing the dataset
            modality (str): 'rgb', 'thermal', or 'combined'
            fusion_type (str): 'early' or 'late' (only used when modality='combined')
            transform: Transform to apply to images
            target_transform: Transform to apply to labels
            split (str): 'train', 'val', or 'test'
        """
        self.root_dir = root_dir
        self.modality = modality
        self.fusion_type = fusion_type
        self.transform = transform
        self.target_transform = target_transform
        self.split = split
        
        # Define emotion classes based on your dataset structure
        self.emotion_classes = {
            'Angry': 0, 'Disgust': 1, 'Fear': 2, 'Happy': 3, 
            'Sad': 4, 'Surprised': 5, 'Neutral': 6
        }
        self.num_classes = len(self.emotion_classes)
        
        # Load data samples
        self.samples = self._load_samples()
        
    def _load_samples(self):
        """Load RGB and thermal image pairs with their labels."""
        samples = []
        
        # Determine which folders to use based on split
        if self.split in ['train', 'val']:
            # Use augmented data for training and validation
            rgb_dir = os.path.join(self.root_dir, 'RgbAug')
            thermal_dir = os.path.join(self.root_dir, 'ThermalAug')
        else:  # test
            # Use original data for testing
            rgb_dir = os.path.join(self.root_dir, 'RGB')
            thermal_dir = os.path.join(self.root_dir, 'Thermal')
        
        if not os.path.exists(rgb_dir):
            raise ValueError(f"RGB directory not found: {rgb_dir}")
        if not os.path.exists(thermal_dir):
            raise ValueError(f"Thermal directory not found: {thermal_dir}")
        
        # Get all image files from RGB directory
        rgb_images = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            rgb_images.extend(glob.glob(os.path.join(rgb_dir, ext)))
        
        # Process each RGB image to find corresponding thermal image
        for rgb_img_path in rgb_images:
            # Extract filename and parse emotion from filename
            filename = os.path.basename(rgb_img_path)
            
            # Parse emotion from filename: T_<Emotion>_<ID>_IRIS_clahe.jpg
            emotion_match = re.match(r'T_(\w+)_\d+_IRIS_clahe\.(jpg|jpeg|png)', filename)
            if emotion_match:
                emotion = emotion_match.group(1)
                
                if emotion in self.emotion_classes:
                    label = self.emotion_classes[emotion]
                    
                    # Find corresponding thermal image
                    thermal_img_path = os.path.join(thermal_dir, filename)
                    
                    if os.path.exists(thermal_img_path):
                        samples.append({
                            'rgb_path': rgb_img_path,
                            'thermal_path': thermal_img_path,
                            'label': label,
                            'emotion': emotion,
                            'filename': filename
                        })
                    else:
                        print(f"Warning: No corresponding thermal image found for {filename}")
                else:
                    print(f"Warning: Unknown emotion '{emotion}' in filename {filename}")
            else:
                print(f"Warning: Could not parse emotion from filename {filename}")
        
        print(f"Loaded {len(samples)} image pairs for {self.split} split")
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        if self.modality == 'rgb':
            # Load only RGB image
            image = Image.open(sample['rgb_path']).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, sample['label']
        
        elif self.modality == 'thermal':
            # Load only thermal image
            image = Image.open(sample['thermal_path']).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, sample['label']
        
        elif self.modality == 'combined':
            # Load both RGB and thermal images
            rgb_image = Image.open(sample['rgb_path']).convert('RGB')
            thermal_image = Image.open(sample['thermal_path']).convert('RGB')
            
            if self.transform:
                rgb_image = self.transform(rgb_image)
                thermal_image = self.transform(thermal_image)
            
            if self.fusion_type == 'early':
                # Early fusion: concatenate along channel dimension
                combined_image = torch.cat([rgb_image, thermal_image], dim=0)
                return combined_image, sample['label']
            else:
                # Late fusion: return both images separately
                return (rgb_image, thermal_image), sample['label']
        
        else:
            raise ValueError(f"Unknown modality: {self.modality}")


class INatDataset(ImageFolder):
    def __init__(self, root, train=True, year=2018, transform=None, target_transform=None,
                 category='name', loader=default_loader):
        self.transform = transform
        self.loader = loader
        self.target_transform = target_transform
        self.year = year
        # assert category in ['kingdom','phylum','class','order','supercategory','family','genus','name']
        path_json = os.path.join(root, f'{"train" if train else "val"}{year}.json')
        with open(path_json) as json_file:
            data = json.load(json_file)

        with open(os.path.join(root, 'categories.json')) as json_file:
            data_catg = json.load(json_file)

        path_json_for_targeter = os.path.join(root, f"train{year}.json")

        with open(path_json_for_targeter) as json_file:
            data_for_targeter = json.load(json_file)

        targeter = {}
        indexer = 0
        for elem in data_for_targeter['annotations']:
            king = []
            king.append(data_catg[int(elem['category_id'])][category])
            if king[0] not in targeter.keys():
                targeter[king[0]] = indexer
                indexer += 1
        self.nb_classes = len(targeter)

        self.samples = []
        for elem in data['images']:
            cut = elem['file_name'].split('/')
            target_current = int(cut[2])
            path_current = os.path.join(root, cut[0], cut[2], cut[3])

            categors = data_catg[target_current]
            target_current_true = targeter[categors[category]]
            self.samples.append((path_current, target_current_true))

    # __getitem__ and __len__ inherited from ImageFolder


def build_dataset(is_train, args):
    transform = build_transform(is_train, args)

    if args.data_set == 'CIFAR':
        dataset = datasets.CIFAR100(args.data_path, train=is_train, transform=transform)
        nb_classes = 100
    elif args.data_set == 'IMNET':
        root = os.path.join(args.data_path, 'train' if is_train else 'val')
        dataset = datasets.ImageFolder(root, transform=transform)
        nb_classes = 1000
    elif args.data_set == 'INAT':
        dataset = INatDataset(args.data_path, train=is_train, year=2018,
                              category=args.inat_category, transform=transform)
        nb_classes = dataset.nb_classes
    elif args.data_set == 'INAT19':
        dataset = INatDataset(args.data_path, train=is_train, year=2019,
                              category=args.inat_category, transform=transform)
        nb_classes = dataset.nb_classes

    return dataset, nb_classes


def build_facial_emotion_dataset(is_train, args):
    """Build facial emotion dataset with specified modality and fusion type."""
    transform = build_transform(is_train, args)
    
    # Determine split based on is_train
    if is_train:
        split = 'train'
    else:
        # For evaluation, we can use either 'val' or 'test'
        # You can modify this based on your needs
        split = 'test'  # Use original data for evaluation
    
    dataset = FacialEmotionDataset(
        root_dir=args.data_path,
        modality=args.modality,
        fusion_type=args.fusion_type,
        transform=transform,
        split=split
    )
    
    return dataset, dataset.num_classes


def build_transform(is_train, args):
    resize_im = args.input_size > 32
    if is_train:
        # this should always dispatch to transforms_imagenet_train
        transform = create_transform(
            input_size=args.input_size,
            is_training=True,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,
            interpolation=args.train_interpolation,
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
        )
        if not resize_im:
            # replace RandomResizedCropAndInterpolation with
            # RandomCrop
            transform.transforms[0] = transforms.RandomCrop(
                args.input_size, padding=4)
        return transform

    t = []
    if resize_im:
        size = int(args.input_size / args.eval_crop_ratio)
        t.append(
            transforms.Resize(size, interpolation=3),  # to maintain same ratio w.r.t. 224 images
        )
        t.append(transforms.CenterCrop(args.input_size))

    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
    return transforms.Compose(t)


class CIFAR10Dataset:
    def __init__(self, root, train=True, transform=None):
        self.root = root
        self.train = train
        self.transform = transform
        self.dataset = datasets.CIFAR10(root=self.root, train=self.train, download=True, transform=self.transform)

    def __getitem__(self, index):
        return self.dataset[index]

    def __len__(self):
        return len(self.dataset)

def build_cifar10_dataset(is_train, args):
    # Define the transform with resizing to 224x224
    if is_train:
        transform = transforms.Compose([
            transforms.Resize(224),  # Resize to 224x224
            transforms.RandomCrop(32, padding=4),
            transforms.Resize(224),  # Resize again to ensure the final size is 224x224 after cropping
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize(224),  # Resize to 224x224 for validation/testing
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

    # Create the CIFAR-10 dataset
    dataset = CIFAR10Dataset(root=args.data_path, train=is_train, transform=transform)

    # CIFAR-10 has a fixed number of classes
    nb_classes = 10

    return dataset, nb_classes