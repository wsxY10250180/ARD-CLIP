import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


def _encode_image(img_path, preprocess, model, all_features_list, device):
    img = Image.open(img_path).convert('RGB')
    image = preprocess(img).unsqueeze(0).to(device)
    return model.encode_image(image, all_features_list, DPAM_layer=20)


def build_anomaly_visual_memory(model, anomaly_ref_json, preprocess, target_transform, device, all_features_list):
    '''Build anomaly visual memory grouped by class and anomaly type.

    Expected JSON format:
        {
            "class_name": {
                "bad": [
                    {
                        "image": "/path/to/image.jpg",
                        "mask": "/path/to/mask.png"
                    }
                ],
                "other_type": ["/path/to/image.jpg"]
            }
        }

    Returns:
        memory_bank[class_name][anomaly_type]['patch'][i]: [1, num_images * L, D]
        memory_bank[class_name][anomaly_type]['global']:   [1, num_images, D]
        memory_bank[class_name][anomaly_type]['mask']:     [num_images, 1, H, W]
        memory_bank[class_name][anomaly_type]['patch_mask']: [1, num_images * L]
    '''
    if not anomaly_ref_json:
        return {}
    if not os.path.exists(anomaly_ref_json):
        raise FileNotFoundError(f"--anomaly_ref_json path not found: {anomaly_ref_json}")

    with open(anomaly_ref_json, 'r') as f:
        ref_paths = json.load(f)

    if not isinstance(ref_paths, dict):
        raise ValueError("Anomaly reference JSON must be {class_name: {anomaly_type: [img_path, ...]}}")

    memory_bank = {}
    model.eval()
    with torch.no_grad():
        for cls_name, type_to_paths in tqdm(ref_paths.items(), desc="Building anomaly memory bank"):
            if not isinstance(type_to_paths, dict):
                raise ValueError(
                    f"Anomaly references for class '{cls_name}' must be "
                    "{anomaly_type: [img_path, ...]}"
                )

            for anomaly_type, paths in type_to_paths.items():
                if isinstance(paths, str):
                    paths = [paths]
                if not isinstance(paths, list):
                    raise ValueError(
                        f"Anomaly references for '{cls_name}/{anomaly_type}' must be a list of paths or dicts"
                    )
                if len(paths) == 0:
                    continue

                for sample in paths:
                    if isinstance(sample, str):
                        img_path = sample
                        mask_path = None
                    elif isinstance(sample, dict):
                        img_path = sample.get('image') or sample.get('img') or sample.get('img_path')
                        mask_path = sample.get('mask') or sample.get('mask_path')
                        if not img_path:
                            raise ValueError(
                                f"Anomaly reference for '{cls_name}/{anomaly_type}' is missing image path"
                            )
                    else:
                        raise ValueError(
                            f"Anomaly reference for '{cls_name}/{anomaly_type}' must be a path or dict"
                        )

                    image_features, patch_features = _encode_image(
                        img_path, preprocess, model, all_features_list, device)

                    if cls_name not in memory_bank:
                        memory_bank[cls_name] = {}
                    if anomaly_type not in memory_bank[cls_name]:
                        memory_bank[cls_name][anomaly_type] = {
                            'patch': [[] for _ in range(len(patch_features))],
                            'global': [],
                            'mask': [],
                            'patch_mask': [],
                            'image_path': [],
                            'mask_path': [],
                        }

                    if mask_path:
                        mask = Image.open(mask_path).convert('L')
                        if target_transform is not None:
                            mask = target_transform(mask)
                        else:
                            mask = torch.from_numpy((np.array(mask) > 0).astype('float32')).unsqueeze(0)
                        mask = torch.where(mask > 0.5, 1.0, 0.0).to(device)
                        memory_bank[cls_name][anomaly_type]['mask'].append(mask)

                        L = patch_features[0].shape[1] - 1
                        H_feat = int(L ** 0.5)
                        # kernel_size = 5  # 根据异常区域大小调整
                        # dilated_mask = F.max_pool2d(mask.unsqueeze(0), kernel_size=kernel_size, stride=1,padding=kernel_size // 2)
                        # patch_mask = F.interpolate(dilated_mask, size=(H_feat, H_feat), mode='nearest')
                        # patch_mask = (patch_mask > 0.5).float()
                        patch_mask = F.interpolate(mask.unsqueeze(0), size=(H_feat, H_feat), mode='nearest')
                        patch_mask = patch_mask.view(1, L)
                        memory_bank[cls_name][anomaly_type]['patch_mask'].append(patch_mask)
                        assert len(torch.where(patch_mask == 1)[0]) != 0
                    memory_bank[cls_name][anomaly_type]['image_path'].append(img_path)
                    memory_bank[cls_name][anomaly_type]['mask_path'].append(mask_path)

                    feat_g = F.normalize(image_features, dim=-1)
                    memory_bank[cls_name][anomaly_type]['global'].append(feat_g)
                    for i, feat in enumerate(patch_features):
                        feat = F.normalize(feat[:, 1:, :], dim=-1)
                        memory_bank[cls_name][anomaly_type]['patch'][i].append(feat)

    for cls_name, type_to_memory in memory_bank.items():
        for anomaly_type, memory in type_to_memory.items():
            for i in range(len(memory['patch'])):
                memory['patch'][i] = torch.cat(memory['patch'][i], dim=1)
            memory['global'] = torch.cat(memory['global'], dim=0).unsqueeze(0)
            if memory['mask']:
                if len(memory['mask']) != len(memory['image_path']):
                    raise ValueError(
                        f"Only some anomaly references for '{cls_name}/{anomaly_type}' include masks"
                    )
                memory['mask'] = torch.stack(memory['mask'], dim=0)
                memory['patch_mask'] = torch.cat(memory['patch_mask'], dim=1)
            else:
                memory['mask'] = None
                memory['patch_mask'] = None

    return memory_bank
