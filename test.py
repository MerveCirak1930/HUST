import mindspore as ms
import mindspore.nn as nn
import mindspore.dataset as ds
from mindspore.dataset.transforms import Compose

from mindcv.models import create_model

import pandas as pd
from tqdm import tqdm
import argparse
import os
os.environ["CUDA_VISIBLE_DEVICES"] ="1" 


from configs import test_config
from datasets import DFGCFrameTestDataset, build_transform
from uilts.view import view_pred_result

import pdb



def predict(args):
    # create dataset
    label_file = os.path.join(args.label_dir, 'test_set'+args.test_phase+'.txt')
    crop_file = None
    if args.crop_file is not None:
        crop_file = os.path.join(args.crop_file, 'test_set'+args.test_phase+'_crop_'+args.crop_type+'.csv')

    dataset_generator = DFGCFrameTestDataset(args.root_dir, label_file, crop_file, crop_ratio=args.crop_ratio, sample=args.sample)
    dataset = ds.GeneratorDataset(dataset_generator, ['img', 'path'], shuffle=False, python_multiprocessing=True)

    transform_list = Compose(build_transform(input_size=args.image_size, aug=args.augmentation))
    dataset = dataset.map(operations=transform_list, input_columns=['img'])
    dataset = dataset.batch(batch_size=args.batch_size, drop_remainder=False)

    num_batches = dataset.get_dataset_size()
    print(f'test set size: {num_batches}, with batch size {args.batch_size}')

    # create model
    network = create_model(
            model_name='convnext_tiny',
            num_classes=1,
            in_channels=3,
            drop_rate=None,
            drop_path_rate=None,
            checkpoint_path=args.ckpt,
            ema=False,
        )
    print('model loaded...')

    model = ms.Model(network)

    image_path_list = []
    pred_list = []
    for batchdata in tqdm(dataset.create_tuple_iterator()):
        pred = list(model.predict(batchdata[0]).asnumpy().squeeze())
        path = list(batchdata[1].asnumpy())
        
        pred_list += pred
        image_path_list += path
    
    view_pred_result(image_path_list, pred_list, label_file, output_path=args.output_path, phase=args.test_phase)
    


if __name__=='__main__':
    ms.set_seed(42)
    ms.set_context(mode=ms.GRAPH_MODE, device_target='GPU')
    test_args = test_config.build_parser()
    parser = argparse.ArgumentParser(parents=[test_args])
    args = parser.parse_args()
    predict(args)