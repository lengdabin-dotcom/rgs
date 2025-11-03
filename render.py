#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
from scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False


def render_set(model_path, name, iteration, views, gaussians, pipeline, background, train_test_exp, separate_sh):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")
    # 新增：如果启用IR，单独保存IR渲染结果
    ir_render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders_ir")
    ir_gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt_ir")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    
    # 判断是否有IR通道（4通道表示RGB 3 + IR 1）
    enable_ir = background.shape[0] >= 4
    if enable_ir:
        makedirs(ir_render_path, exist_ok=True)
        makedirs(ir_gts_path, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc="渲染进度")):
        rendering = render(view, gaussians, pipeline, background, use_trained_exp=train_test_exp, separate_sh=separate_sh)["render"]
        gt = view.original_image

        # 禁用train_test_exp的图像裁剪以确保标准评估
        if train_test_exp:
            print("警告: train_test_exp模式的图像裁剪已被禁用以确保评估标准性！")
            # 不再执行右半幅裁剪
            # rendering = rendering[..., rendering.shape[-1] // 2:]
            # gt = gt[..., gt.shape[-1] // 2:]

        # 保存RGB渲染结果（前3通道）
        torchvision.utils.save_image(rendering[:3, :, :], os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt[:3, :, :], os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))
        
        # 如果有IR通道，单独保存IR渲染结果（第4通道，灰度图）
        if enable_ir and rendering.shape[0] >= 4 and gt.shape[0] >= 4:
            # 保存单通道灰度图
            ir_render = rendering[3:4, :, :]
            ir_gt = gt[3:4, :, :]
            torchvision.utils.save_image(ir_render, os.path.join(ir_render_path, '{0:05d}'.format(idx) + ".png"))
            torchvision.utils.save_image(ir_gt, os.path.join(ir_gts_path, '{0:05d}'.format(idx) + ".png"))

def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, separate_sh: bool):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

        # 背景颜色：前三通道为RGB背景，IR通道（1通道）背景设为0
        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        if getattr(dataset, 'enable_ir', False):
            # IR使用单通道黑色背景
            bg_color = bg_color + [0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
             render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, dataset.train_test_exp, separate_sh)

        if not skip_test:
             render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background, dataset.train_test_exp, separate_sh)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, SPARSE_ADAM_AVAILABLE)