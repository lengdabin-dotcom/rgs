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

import os
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, get_expon_lr_func
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

try:
    from lpipsPyTorch import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except:
    FUSED_SSIM_AVAILABLE = False

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):

    if not SPARSE_ADAM_AVAILABLE and opt.optimizer_type == "sparse_adam":
        sys.exit(f"Trying to use sparse adam but it is not installed, please install the correct rasterizer using pip install [3dgs_accel].")

    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    # 背景颜色：前三通道为RGB背景，IR通道（1通道）背景设为0
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    if getattr(dataset, 'enable_ir', False):
        # IR使用单通道黑色背景
        bg_color = bg_color + [0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE 
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)

    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    ema_loss_for_log = 0.0
    ema_Ll1depth_for_log = 0.0
    ema_psnr_for_log = 0.0
    ema_ssim_for_log = 0.0
    
    # 数据归一化验证：检查第一批图像的数据范围
    if len(viewpoint_stack) > 0:
        sample_cam = viewpoint_stack[0]
        sample_image = sample_cam.original_image
        print(f"\n{'='*80}")
        print("数据归一化验证")
        print(f"{'='*80}")
        if sample_image.shape[0] >= 4:
            # RGB+IR模式（4通道）
            rgb_channels = sample_image[:3, ...]
            ir_channels = sample_image[3:4, ...]
            print(f"RGB通道 (前3通道):")
            print(f"  形状: {rgb_channels.shape}")
            print(f"  数据范围: [{rgb_channels.min().item():.6f}, {rgb_channels.max().item():.6f}]")
            print(f"  均值: {rgb_channels.mean().item():.6f}")
            print(f"  标准差: {rgb_channels.std().item():.6f}")
            print(f"IR通道 (第4通道):")
            print(f"  形状: {ir_channels.shape}")
            print(f"  数据范围: [{ir_channels.min().item():.6f}, {ir_channels.max().item():.6f}]")
            print(f"  均值: {ir_channels.mean().item():.6f}")
            print(f"  标准差: {ir_channels.std().item():.6f}")
            
            # 验证范围
            rgb_valid = (rgb_channels.min() >= 0.0 and rgb_channels.max() <= 1.0)
            ir_valid = (ir_channels.min() >= 0.0 and ir_channels.max() <= 1.0)
            
            if rgb_valid and ir_valid:
                print(f"\n✓ RGB和IR通道都已正确归一化到[0, 1]范围")
            else:
                print(f"\n❌ 警告: 数据范围异常！")
                if not rgb_valid:
                    print(f"  - RGB通道超出[0, 1]范围")
                if not ir_valid:
                    print(f"  - IR通道超出[0, 1]范围")
                print(f"  这可能导致训练不稳定或损失计算不准确")
        else:
            # 仅RGB模式
            print(f"RGB通道:")
            print(f"  形状: {sample_image.shape}")
            print(f"  数据范围: [{sample_image.min().item():.6f}, {sample_image.max().item():.6f}]")
            print(f"  均值: {sample_image.mean().item():.6f}")
            print(f"  标准差: {sample_image.std().item():.6f}")
            
            rgb_valid = (sample_image.min() >= 0.0 and sample_image.max() <= 1.0)
            if rgb_valid:
                print(f"\n✓ RGB通道已正确归一化到[0, 1]范围")
            else:
                print(f"\n❌ 警告: RGB数据范围超出[0, 1]")
        print(f"{'='*80}\n")

    # 设置 TF32（对 Ampere+ GPU 有效）
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass

    # AMP autocast 设置
    amp_dtype = torch.bfloat16 if getattr(pipe, 'amp_dtype', 'bf16') == 'bf16' else torch.float16

    # 可选：对渲染函数进行 torch.compile
    render_fn = render
    if getattr(pipe, 'use_compile', False):
        try:
            render_fn = torch.compile(render, mode="max-autotune")
            print("[INFO] torch.compile 已启用")
            # 抑制 torch._dynamo 报错以在失败时自动回退到 eager
            try:
                import torch._dynamo as _dynamo
                _dynamo.config.suppress_errors = True
            except Exception:
                pass
        except Exception as e:
            print(f"[WARN] torch.compile 启用失败，将回退到未编译版本: {e}")
            render_fn = render

    ir_loss_weight = max(getattr(opt, 'ir_loss_weight', 4.0), 0.0)
    ir_saturation_weight = max(getattr(opt, 'ir_saturation_weight', 0.0), 0.0)

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifier=scaling_modifer, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # 参数分离与相位训练（解耦不透明度）
        separation_enabled = getattr(opt, 'enable_parameter_separation', False)
        if separation_enabled and iteration >= getattr(opt, 'separation_start_iter', 0):
            phase_len = max(1, getattr(opt, 'phase_switch_interval', 1000))
            phase_index = ((iteration - opt.separation_start_iter) // phase_len) % 4
            # 0: 几何(位置/尺度/旋转)；1: 不透明度；2: RGB特征；3: IR特征
            if phase_index == 0:
                active_names = {"xyz", "scaling", "rotation"}
            elif phase_index == 1:
                active_names = {"opacity", "opacity_ir"}
            elif phase_index == 2:
                active_names = {"f_dc", "f_rest"}
            else:
                active_names = {"f_ir_dc", "f_ir_rest"}

            # 根据相位屏蔽学习率（将非当前相位的学习率设为0）
            for group in gaussians.optimizer.param_groups:
                name = group.get("name", "")
                init_lr = group.get("initial_lr", group["lr"]) if name != "xyz" else group["lr"]
                if name in active_names:
                    # xyz的lr已由scheduler更新，保持不变；其余恢复到initial_lr
                    if name != "xyz":
                        group["lr"] = init_lr
                else:
                    group["lr"] = 0.0

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
        # --- Mip-Splatting: 定期更新采样率 ---
        if iteration > 0 and iteration % opt.sampling_rate_update_interval == 0:
            with torch.no_grad():
                gaussians.update_sampling_rate(scene.getTrainCameras())
        # --- Mip-Splatting: 添加结束 ---
        # 多相机微批次采样与累计
        if (iteration - 1) == debug_from:
            pipe.debug = True

        batch_size = max(1, getattr(opt, 'batch_cameras', 1))
        total_loss = 0.0
        avg_Ll1_value = 0.0
        avg_Ll1depth_value = 0.0
        avg_psnr_value = 0.0
        avg_ssim_value = 0.0
        avg_ir_saturation_value = 0.0
        batch_viewspace_points = []
        batch_visibility_filters = []
        batch_radii_list = []

        for _ in range(batch_size):
            if not viewpoint_stack:
                viewpoint_stack = scene.getTrainCameras().copy()
                viewpoint_indices = list(range(len(viewpoint_stack)))
            rand_idx = randint(0, len(viewpoint_indices) - 1)
            viewpoint_cam = viewpoint_stack.pop(rand_idx)
            vind = viewpoint_indices.pop(rand_idx)

            # 随机背景仅作用于RGB三通道，IR通道恒为0
            if opt.random_background:
                if background.shape[0] >= 4:
                    # 4通道模式：RGB随机，IR全黑
                    bg = torch.cat([torch.rand((3), device="cuda"), torch.zeros(1, device="cuda")], dim=0)
                else:
                    bg = torch.rand((3), device="cuda")
            else:
                bg = background

            # 渲染与损失计算：可选AMP
            use_amp = getattr(pipe, 'use_amp', False)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    try:
                        render_pkg = render_fn(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)
                    except Exception as e:
                        print(f"[WARN] 编译渲染函数在运行时失败，自动回退到 eager: {e}")
                        render_fn = render
                        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)
            else:
                try:
                    render_pkg = render_fn(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)
                except Exception as e:
                    print(f"[WARN] 编译渲染函数在运行时失败，自动回退到 eager: {e}")
                    render_fn = render
                    render_pkg = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)

            image_clamped = render_pkg["render"]
            image_raw = render_pkg.get("render_raw", image_clamped)
            viewspace_point_tensor = render_pkg["viewspace_points"]
            visibility_filter = render_pkg["visibility_filter"]
            radii = render_pkg["radii"]

            gt_image = viewpoint_cam.original_image.cuda()
            alpha_mask = viewpoint_cam.alpha_mask.cuda() if viewpoint_cam.alpha_mask is not None else None

            rgb_raw = image_raw[:3, ...]
            rgb_clamped = image_clamped[:3, ...]
            gt_rgb = gt_image[:3, ...]

            ir_raw = image_raw[3:4, ...] if image_raw.shape[0] >= 4 else None
            ir_clamped = image_clamped[3:4, ...] if image_clamped.shape[0] >= 4 else None
            gt_ir = gt_image[3:4, ...] if gt_image.shape[0] >= 4 else None

            if alpha_mask is not None:
                rgb_raw = rgb_raw * alpha_mask
                rgb_clamped = rgb_clamped * alpha_mask
                gt_rgb = gt_rgb * alpha_mask
                if ir_raw is not None:
                    ir_raw = ir_raw * alpha_mask
                    ir_clamped = ir_clamped * alpha_mask
                    gt_ir = gt_ir * alpha_mask

            # 若包含 IR 通道（4通道），则分别对 RGB 与 IR 计算 L1 与 SSIM
            if ir_raw is not None and gt_ir is not None:
                Ll1_rgb = l1_loss(rgb_raw, gt_rgb)
                Ll1_ir = l1_loss(ir_raw, gt_ir)
                if FUSED_SSIM_AVAILABLE:
                    ssim_rgb = fused_ssim(rgb_clamped.unsqueeze(0), gt_rgb.unsqueeze(0))
                    # 扩展IR为3通道以使用SSIM
                    ssim_ir = fused_ssim(ir_clamped.repeat(1, 3, 1, 1).unsqueeze(0), gt_ir.repeat(1, 3, 1, 1).unsqueeze(0))
                else:
                    ssim_rgb = ssim(rgb_clamped, gt_rgb)
                    ssim_ir = ssim(ir_clamped, gt_ir) # ssim in loss_utils handles 1 channel

                Ll1 = (Ll1_rgb * 3 + ir_loss_weight * Ll1_ir) / (3.0 + ir_loss_weight) # Weighted average by channels
                ssim_value = (ssim_rgb * 3 + ir_loss_weight * ssim_ir) / (3.0 + ir_loss_weight)
            else:
                Ll1 = l1_loss(rgb_raw, gt_rgb)
                if FUSED_SSIM_AVAILABLE:
                    ssim_value = fused_ssim(rgb_clamped.unsqueeze(0), gt_rgb.unsqueeze(0))
                else:
                    ssim_value = ssim(rgb_clamped, gt_rgb)

            loss_k = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

            Ll1depth_pure = 0.0
            Ll1depth = 0.0
            if depth_l1_weight(iteration) > 0 and viewpoint_cam.depth_reliable:
                invDepth = render_pkg["depth"]
                mono_invdepth = viewpoint_cam.invdepthmap.cuda()
                depth_mask = viewpoint_cam.depth_mask.cuda()
                Ll1depth_pure = torch.abs((invDepth  - mono_invdepth) * depth_mask).mean()
                Ll1depth = depth_l1_weight(iteration) * Ll1depth_pure 
                loss_k += Ll1depth
                Ll1depth = Ll1depth.item()

            # IR饱和度正则项
            saturation_loss = torch.tensor(0.0, device=image_raw.device)
            if ir_raw is not None and ir_saturation_weight > 0.0:
                over = torch.relu(ir_raw - 1.0)
                under = torch.relu(-ir_raw)
                saturation_loss = (over + under).mean()
                loss_k += ir_saturation_weight * saturation_loss
            avg_ir_saturation_value = avg_ir_saturation_value + (float(saturation_loss.detach().item()) / batch_size)

            # 计算PSNR和SSIM用于训练监控
            with torch.no_grad():
                # 对4通道数据，分别计算RGB和IR的PSNR然后平均
                if ir_clamped is not None and gt_ir is not None:
                    train_psnr_rgb = psnr(rgb_clamped, gt_rgb).mean()
                    train_psnr_ir = psnr(ir_clamped, gt_ir).mean()
                    train_psnr = (train_psnr_rgb * 3 + train_psnr_ir) / 4.0 # Weighted average
                else:
                    train_psnr = psnr(rgb_clamped, gt_rgb).mean()
                train_ssim = ssim_value if isinstance(ssim_value, torch.Tensor) else torch.tensor(ssim_value)
            
            # 累计
            total_loss = total_loss + (loss_k / batch_size)
            avg_Ll1_value = avg_Ll1_value + (Ll1.item() / batch_size)
            avg_Ll1depth_value = avg_Ll1depth_value + (float(Ll1depth) / batch_size)
            avg_psnr_value = avg_psnr_value + (train_psnr.item() / batch_size)
            avg_ssim_value = avg_ssim_value + (train_ssim.item() / batch_size)
            batch_viewspace_points.append(viewspace_point_tensor)
            batch_visibility_filters.append(visibility_filter)
            batch_radii_list.append(radii)

        # 用累计损失进行一次反传
        loss = total_loss
        Ll1 = torch.tensor(avg_Ll1_value, device="cuda")
        Ll1depth = avg_Ll1depth_value
        loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log
            ema_psnr_for_log = 0.4 * avg_psnr_value + 0.6 * ema_psnr_for_log
            ema_ssim_for_log = 0.4 * avg_ssim_value + 0.6 * ema_ssim_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}", "PSNR": f"{ema_psnr_for_log:.{4}f}", "SSIM": f"{ema_ssim_for_log:.{4}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # 记录训练指标到TensorBoard（每100步记录一次）
            if tb_writer and iteration % 100 == 0:
                tb_writer.add_scalar('train/loss', ema_loss_for_log, iteration)
                tb_writer.add_scalar('train/l1_loss', Ll1.item(), iteration)
                tb_writer.add_scalar('train/psnr', ema_psnr_for_log, iteration)
                tb_writer.add_scalar('train/ssim', ema_ssim_for_log, iteration)
                if ema_Ll1depth_for_log > 0:
                    tb_writer.add_scalar('train/depth_loss', ema_Ll1depth_for_log, iteration)
                if ir_saturation_weight > 0.0:
                    tb_writer.add_scalar('train/ir_saturation_loss', avg_ir_saturation_value, iteration)

            # Log and save
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp), dataset.train_test_exp)
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # Densification
            if iteration < opt.densify_until_iter:
                # 合并微批次半径为逐元素最大值（保持长度为N），避免与点云长度不匹配
                combined_max_radii = None
                if len(batch_radii_list) > 0:
                    combined_max_radii = torch.stack(batch_radii_list, dim=0).max(dim=0).values
                    visible_mask = combined_max_radii > 0
                    gaussians.max_radii2D[visible_mask] = torch.max(gaussians.max_radii2D[visible_mask], combined_max_radii[visible_mask])
                    for vsp, vis in zip(batch_viewspace_points, batch_visibility_filters):
                        gaussians.add_densification_stats(vsp, vis)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    use_radii = combined_max_radii if combined_max_radii is not None else radii
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold, use_radii)
                
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                # 曝光参数仅在RGB特征相位更新（或未启用分离时始终更新）
                if (not separation_enabled) or (separation_enabled and iteration >= getattr(opt, 'separation_start_iter', 0) and (((iteration - opt.separation_start_iter) // max(1, getattr(opt, 'phase_switch_interval', 1000))) % 4) == 2):
                    gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none = True)
                if use_sparse_adam:
                    # 稀疏优化的可见性基于逐元素最大半径（长度为N）
                    use_radii = combined_max_radii if 'combined_max_radii' in locals() and combined_max_radii is not None else radii
                    visible = use_radii > 0
                    gaussians.optimizer.step(visible, use_radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none = True)
                else:
                    gaussians.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, train_test_exp):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                ssim_test = 0.0
                lpips_test = 0.0
                
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    # 禁用train_test_exp的图像裁剪以确保标准评估
                    if train_test_exp:
                        print("警告: train_test_exp模式的图像裁剪已被禁用以确保评估标准性！")
                        # 不再执行右半幅裁剪
                        # image = image[..., image.shape[-1] // 2:]
                        # gt_image = gt_image[..., gt_image.shape[-1] // 2:]
                    
                    if tb_writer and (idx < 5):
                        # 仅可视化RGB三通道
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[:3][None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[:3][None], global_step=iteration)
                    
                    # 计算各项指标
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                    
                    # 计算SSIM
                    if image.shape[0] >= 4:
                        # RGB+IR模式（4通道），分别计算RGB和IR的SSIM
                        ssim_rgb = ssim(image[:3, ...], gt_image[:3, ...])
                        ssim_ir = ssim(image[3:4, ...], gt_image[3:4, ...])
                        ssim_val = (ssim_rgb * 3 + ssim_ir) / 4.0 # Channel weighted
                    else:
                        ssim_val = ssim(image, gt_image)
                    ssim_test += ssim_val
                    
                    # 计算LPIPS（仅对RGB通道）
                    if LPIPS_AVAILABLE:
                        try:
                            rgb_image = image[:3, ...].unsqueeze(0) if image.shape[0] > 3 else image.unsqueeze(0)
                            rgb_gt = gt_image[:3, ...].unsqueeze(0) if gt_image.shape[0] > 3 else gt_image.unsqueeze(0)
                            lpips_val = lpips(rgb_image, rgb_gt, net_type='vgg')
                            lpips_test += lpips_val
                        except Exception as e:
                            print(f"LPIPS计算失败: {e}")
                
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                ssim_test /= len(config['cameras'])
                if LPIPS_AVAILABLE:
                    lpips_test /= len(config['cameras'])
                
                # 打印评估结果
                print("\n[ITER {}] Evaluating {}:".format(iteration, config['name']))
                print("  L1:    {:.7f}".format(l1_test.item() if isinstance(l1_test, torch.Tensor) else l1_test))
                print("  PSNR:  {:.4f}".format(psnr_test.item() if isinstance(psnr_test, torch.Tensor) else psnr_test))
                print("  SSIM:  {:.4f}".format(ssim_test.item() if isinstance(ssim_test, torch.Tensor) else ssim_test))
                if LPIPS_AVAILABLE:
                    print("  LPIPS: {:.4f}".format(lpips_test.item() if isinstance(lpips_test, torch.Tensor) else lpips_test))
                
                # 记录到TensorBoard
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/psnr', psnr_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/ssim', ssim_test, iteration)
                    if LPIPS_AVAILABLE:
                        tb_writer.add_scalar(config['name'] + '/lpips', lpips_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            # 记录IR不透明度直方图（若存在）
            if hasattr(scene.gaussians, 'get_opacity_ir'):
                tb_writer.add_histogram("scene/opacity_ir_histogram", scene.gaussians.get_opacity_ir, iteration)
            tb_writer.add_scalar('scene/total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[1_000, 2_000, 3_000, 5_000, 7_000, 10_000, 15_000, 20_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument('--disable_viewer', action='store_true', default=False)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)

    # All done
    print("\nTraining complete.")
