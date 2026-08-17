import cv2
import os
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib
import matplotlib.pyplot as plt
from glob import glob
import tifffile as tiff


def denormalization(x, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    mean = np.array(mean)
    std = np.array(std)
    x = (((x.transpose(1, 2, 0) * std) + mean) * 255.).astype(np.uint8)
    return x


class Visualizer(object):
    def __init__(self, root, prefix=''):
        self.root = root
        os.makedirs(self.root, exist_ok=True)

    def plot(self, test_imgs, scores):
        """
        Args:
            test_imgs (ndarray): shape (N, 3, h, w)
            scores (ndarray): shape (N, h, w)
            gt_masks (ndarray): shape (N, 1, h, w)
        """
        output_paths = []
        gt_paths = []
        imgs_path = []
        scores_path = []
        for p in os.walk(scores):
            if p[0][-4:] != 'good' and p[0][-2:] != 'ok' and len(p[1]) == 0:
                for _p in p[-1]:
                    scores_path.append(os.path.join(p[0], _p))
                    i_path = os.path.join(test_imgs,*os.path.join(p[0], _p).split('/')[-4:]).split('.')[0]
                    i_path = glob(i_path + '.*')[0]
                    imgs_path.append(i_path)
                    g_path = i_path.replace('test', 'ground_truth').split('.')[0]
                    g_path = glob(g_path + '*.*')[0]
                    gt_paths.append(g_path)
                    output_paths.append(os.path.join(self.root,*os.path.join(p[0], _p).split('/')[-4:]).split('.')[0]+'.png')
        assert len(gt_paths) == len(imgs_path) == len(scores_path) == len(output_paths), "璺緞鏁伴噺涓嶇粺涓€"

        scores = [tiff.imread(_).astype(np.float32) for _ in scores_path]
        test_imgs = [cv2.cvtColor(cv2.imread(_), cv2.COLOR_BGR2RGB) for _ in imgs_path]
        gt_masks = [cv2.imread(_)[:,:,0] for _ in gt_paths]

        for i in range(len(scores)):
            img = test_imgs[i]
            gt_mask = gt_masks[i]
            score = scores[i]
            score = gaussian_filter(score, sigma=4)

            finite = score[np.isfinite(score)]
            if finite.size == 0:
                plt.close()
                continue
            vmin = float(finite.min())
            vmax = float(np.percentile(finite, 99))
            if vmax <= vmin:
                vmax = vmin + 1e-6
            norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)

            height, width = img.shape[:2]
            dpi = 300
            fig_img, ax_img = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
            fig_img.subplots_adjust(left=0, right=1, bottom=0, top=1)
            ax_img.axes.xaxis.set_visible(False)
            ax_img.axes.yaxis.set_visible(False)

            ax_img.imshow(img, interpolation='none')
            ax_img.imshow(score, cmap='jet', norm=norm, interpolation='none', alpha=0.8)
            dir = os.path.dirname(output_paths[i])
            os.makedirs(dir) if not os.path.exists(dir) else None
            fig_img.savefig(output_paths[i], dpi=dpi, bbox_inches='tight', pad_inches=0)
            # if img_types[i] == 'good':
            #     if img_scores[i] <= img_threshold:
            #         fig_img.savefig(os.path.join(self.root, 'normal_ok', img_types[i] + '_' + file_names[i]), dpi=300)
            #     else:
            #         fig_img.savefig(os.path.join(self.root, 'normal_nok', img_types[i] + '_' + file_names[i]), dpi=300)
            # else:
            #     if img_scores[i] > img_threshold:
            #         fig_img.savefig(os.path.join(self.root, 'anomaly_ok', img_types[i] + '_' + file_names[i]), dpi=300)
            #     else:
            #         fig_img.savefig(os.path.join(self.root, 'anomaly_nok', img_types[i] + '_' + file_names[i]), dpi=300)

            plt.close()


if __name__ == '__main__':
    vis = Visualizer('/gpool/home/wangshaoxiong/Repr/ARD-CLIP/results/anomaly_maps/brats_shot1_baseline_map/seed=111/brats_vis')
    vis.plot('/gpool/home/wangshaoxiong/dataset/brats',
             '/gpool/home/wangshaoxiong/Repr/ARD-CLIP/results/anomaly_maps/brats_shot1_baseline_map/seed=111/brats')