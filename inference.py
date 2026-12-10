import os
import sys
import tarfile
import argparse
import numpy as np
from PIL import Image
import cv2
from six.moves import urllib
parser = argparse.ArgumentParser(description='Body measurement inference')
parser.add_argument('-i', '--input_dir', type=str, required=True, help='Front image path (required)')
parser.add_argument('-ht', '--height', type=float, required=True, help='Subject height in centimeters (float allowed).')
parser.add_argument('--side', type=str, default=None, help='Side image path (required for canonical_multiview).')
parser.add_argument('--beta_weight', type=float, default=0.5, help='Side beta blend weight in [0,1]; unused by product Path C.')
parser.add_argument(
	'--side_mode',
	type=str,
	default='silhouette',
	choices=['silhouette', 'beta_avg'],
	help='Retained for CLI compatibility; Path C uses regularized shared-beta fit.',
)
parser.add_argument(
	'--fit_steps',
	type=int,
	default=80,
	help='Adam steps for HMR2 Path C regularized shared-beta fit (default 80).',
)
parser.add_argument(
	'--backend',
	type=str,
	default='hmr2',
	choices=['hmr2'],
	help='Mesh recovery backend: hmr2 (4D-Humans) only. HMR1 is disabled.',
)
parser.add_argument(
	'--debug_viz',
	action='store_true',
	help='HMR2 only: dump pre/mid/post debug images under --debug_dir (default off).',
)
parser.add_argument(
	'--debug_dir',
	type=str,
	default='debug_viz',
	help='Directory root for HMR2 --debug_viz outputs (default debug_viz).',
)
parser.add_argument(
	'--measure_mode',
	type=str,
	default='canonical_multiview',
	choices=['canonical_multiview'],
	help='HMR2 measure path: canonical_multiview (Path C) only. Other modes disabled.',
)
args = parser.parse_args()
dir_name = args.input_dir

# DISABLED: not part of HMR2 canonical_multiview product path (HMR1 DeepLab helpers)
if False:
	def create_pascal_label_colormap():
		colormap = np.zeros((256, 3), dtype=int)
		ind = np.arange(256, dtype=int)
		for shift in reversed(range(8)):
			for channel in range(3):
				colormap[:, channel] |= ((ind >> channel) & 1) << shift
			ind >>= 3
		return colormap

	def label_to_color_image(label):
		if label.ndim != 2:
			raise ValueError('Expect 2-D input label')
		colormap = create_pascal_label_colormap()
		if np.max(label) >= len(colormap):
			raise ValueError('label value too large.')
		return colormap[label]

	def remove_background(deeplab_model, image_path):
		"""DeepLab person mask; returns BGR image with white background."""
		image = Image.open(image_path)
		res_im, seg = deeplab_model.run(image)
		seg = cv2.resize(seg.astype(np.uint8), image.size)
		mask_sel = (seg == 15).astype(np.float32)
		mask = 255 * mask_sel.astype(np.uint8)
		img = np.array(image)
		img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
		res = cv2.bitwise_and(img, img, mask=mask)
		bg_removed = res + (255 - cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
		return bg_removed
# END DISABLED

#######################################################################################
# Product path: HMR2 + canonical_multiview only
if args.backend != 'hmr2':
	raise SystemExit(
		"Only --backend hmr2 is enabled (got %r). HMR1 is disabled." % args.backend
	)
if args.measure_mode != 'canonical_multiview':
	raise SystemExit(
		"Only --measure_mode canonical_multiview is enabled (got %r)."
		% args.measure_mode
	)
if not args.side:
	raise SystemExit(
		"canonical_multiview requires --side <side_image_path>"
	)

# HMR2 path: no DeepLab / TF HMR; YOLO person box inside hmr2_backend.
if not os.environ.get('HOME'):
	os.environ['HOME'] = os.environ.get('USERPROFILE', '')
from demo_hmr2 import main_hmr2
front_bgr = cv2.imread(dir_name)
if front_bgr is None:
	raise FileNotFoundError('Could not read front image: %s' % dir_name)
side_bgr = cv2.imread(args.side)
if side_bgr is None:
	raise FileNotFoundError('Could not read side image: %s' % args.side)
main_hmr2(
	front_bgr,
	args.height,
	side_img=side_bgr,
	beta_weight=args.beta_weight,
	side_mode=args.side_mode,
	fit_steps=args.fit_steps,
	debug_viz=bool(args.debug_viz),
	debug_dir=args.debug_dir,
	measure_mode=args.measure_mode,
)
sys.exit(0)

# DISABLED: not part of HMR2 canonical_multiview product path (HMR1 TensorFlow + DeepLab)
if False:
	import tensorflow as tf
	from demo import main
	class DeepLabModel(object):
		"""Class to load deeplab model and run inference."""
		INPUT_TENSOR_NAME = 'ImageTensor:0'
		OUTPUT_TENSOR_NAME = 'SemanticPredictions:0'
		INPUT_SIZE = 513
		FROZEN_GRAPH_NAME = 'frozen_inference_graph'
		def __init__(self, tarball_path):
			self.graph = tf.Graph()
			graph_def = None
			tar_file = tarfile.open(tarball_path)
			for tar_info in tar_file.getmembers():
				if self.FROZEN_GRAPH_NAME in os.path.basename(tar_info.name):
					file_handle = tar_file.extractfile(tar_info)
					graph_def = tf.GraphDef.FromString(file_handle.read())
					break
			tar_file.close()
			if graph_def is None:
				raise RuntimeError('Cannot find inference graph in tar archive.')
			with self.graph.as_default():
				tf.import_graph_def(graph_def, name='')
			self.sess = tf.Session(graph=self.graph)

		def run(self, image):
			width, height = image.size
			resize_ratio = 1.0 * self.INPUT_SIZE / max(width, height)
			target_size = (int(resize_ratio * width), int(resize_ratio * height))
			resized_image = image.convert('RGB').resize(target_size, Image.ANTIALIAS)
			batch_seg_map = self.sess.run(
				self.OUTPUT_TENSOR_NAME,
				feed_dict={self.INPUT_TENSOR_NAME: [np.asarray(resized_image)]})
			seg_map = batch_seg_map[0]
			return resized_image, seg_map

	MODEL_NAME = 'xception_coco_voctrainval'
	_DOWNLOAD_URL_PREFIX = 'http://download.tensorflow.org/models/'
	_MODEL_URLS = {
		'mobilenetv2_coco_voctrainaug':
			'deeplabv3_mnv2_pascal_train_aug_2018_01_29.tar.gz',
		'mobilenetv2_coco_voctrainval':
			'deeplabv3_mnv2_pascal_trainval_2018_01_29.tar.gz',
		'xception_coco_voctrainaug':
			'deeplabv3_pascal_train_aug_2018_01_04.tar.gz',
		'xception_coco_voctrainval':
			'deeplabv3_pascal_trainval_2018_01_04.tar.gz',
	}
	_TARBALL_NAME = _MODEL_URLS[MODEL_NAME]
	model_dir = 'deeplab_model'
	if not os.path.exists(model_dir):
		tf.gfile.MakeDirs(model_dir)
	download_path = os.path.join(model_dir, _TARBALL_NAME)
	if not os.path.exists(download_path):
		print('downloading model to %s, this might take a while...' % download_path)
		urllib.request.urlretrieve(_DOWNLOAD_URL_PREFIX + _MODEL_URLS[MODEL_NAME],
					 download_path)
		print('download completed! loading DeepLab model...')
	MODEL = DeepLabModel(download_path)
	print('model loaded successfully!')
	bg_removed = remove_background(MODEL, dir_name)
	side_bg = None
	if args.side:
		side_bg = remove_background(MODEL, args.side)
		print('Using front+side beta fusion (beta_weight=%s)' % args.beta_weight)
	main(bg_removed, args.height, None, side_img=side_bg, beta_weight=args.beta_weight)
# END DISABLED
