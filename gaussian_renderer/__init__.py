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
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, separate_sh = False, override_color = None, use_trained_exp=False):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
     # --- Mip-Splatting: 2D Mip 滤波器近似实现 ---
    mip_2d_variance = getattr(pipe, 'mip_filter_2d_variance', 0.1)

    # 简单的近似：当相机离场景中心较远时，增加 scaling_modifier
    scene_center = pc.get_xyz.detach().mean(dim=0)
    cam_dist = torch.norm(viewpoint_camera.camera_center - scene_center)
    
    # 经验性公式：基础值为1，加上一个与距离相关的项。0.1为经验缩放因子，可调。
    dynamic_scaling_modifier = scaling_modifier * (1.0 + mip_2d_variance * cam_dist * 0.1)
    # --- Mip-Splatting: 添加结束 ---
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=dynamic_scaling_modifier, # <--- 修改此行
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        antialiasing=pipe.antialiasing
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity
    opacity_ir = getattr(pc, 'get_opacity_ir', None)

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None

    if pipe.compute_cov3D_python:
       cov3D_precomp = pc.get_covariance(dynamic_scaling_modifier) # <--- 修改此行
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        # 改造：若启用IR模式，分别计算RGB和IR的视角相关颜色
        enable_ir_mode = (bg_color.shape[0] == 4)
        if enable_ir_mode:
            # 计算归一化的观察方向
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)

            # 1. 计算RGB颜色
            shs_rgb_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            rgb_precomp = torch.clamp(eval_sh(pc.active_sh_degree, shs_rgb_view, dir_pp_normalized) + 0.5, 0.0, 1.0)

            # 2. 计算IR颜色（单通道灰度）
            if hasattr(pc, 'get_features_ir'):
                shs_ir_view = pc.get_features_ir.transpose(1, 2).view(-1, 1, (pc.max_sh_degree+1)**2)
                ir_precomp = torch.clamp(eval_sh(pc.active_sh_degree, shs_ir_view, dir_pp_normalized) + 0.5, 0.0, 1.0)
                # 3. 分开保留，稍后分别渲染
                colors_precomp = (rgb_precomp, ir_precomp)
            else:
                # 兼容旧模型：如果不存在 get_features_ir, 则只使用RGB
                colors_precomp = (rgb_precomp, None)
        else:
            if pipe.convert_SHs_python:
                shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
                dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
                dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
                sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
                colors_precomp = torch.clamp(sh2rgb + 0.5, 0.0, 1.0)
            else:
                if separate_sh:
                    dc, shs = pc.get_features_dc, pc.get_features_rest
                else:
                    shs = pc.get_features
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    if isinstance(colors_precomp, tuple):
        # 启用IR模式：分别渲染RGB与IR
        rgb_precomp, ir_precomp = colors_precomp

        # RGB pass
        raster_settings_rgb = GaussianRasterizationSettings(
            image_height=int(viewpoint_camera.image_height),
            image_width=int(viewpoint_camera.image_width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=bg_color[:3],
            scale_modifier=dynamic_scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform,
            projmatrix=viewpoint_camera.full_proj_transform,
            sh_degree=pc.active_sh_degree,
            campos=viewpoint_camera.camera_center,
            prefiltered=False,
            debug=pipe.debug,
            antialiasing=pipe.antialiasing
        )
        rasterizer_rgb = GaussianRasterizer(raster_settings=raster_settings_rgb)

        rendered_rgb, radii, depth_image = rasterizer_rgb(
            means3D = means3D,
            means2D = means2D,
            shs = None,
            colors_precomp = rgb_precomp,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp)

        # IR pass: 使用单通道渲染
        ir_bg = bg_color[3:4] # 单通道背景
        
        raster_settings_ir = GaussianRasterizationSettings(
            image_height=int(viewpoint_camera.image_height),
            image_width=int(viewpoint_camera.image_width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=ir_bg,
            scale_modifier=dynamic_scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform,
            projmatrix=viewpoint_camera.full_proj_transform,
            sh_degree=pc.active_sh_degree,
            campos=viewpoint_camera.camera_center,
            prefiltered=False,
            debug=pipe.debug,
            antialiasing=pipe.antialiasing
        )
        rasterizer_ir = GaussianRasterizer(raster_settings=raster_settings_ir)
        
        # 修复：明确使用 get_opacity_ir 属性，如果存在则使用，否则回退到RGB的不透明度
        if hasattr(pc, 'get_opacity_ir') and pc.get_opacity_ir is not None:
            ir_opacity_tensor = pc.get_opacity_ir
        else:
            ir_opacity_tensor = opacity
        
        if ir_precomp is None:
             ir_precomp = torch.zeros((rgb_precomp.shape[0], 1), device=rgb_precomp.device, dtype=rgb_precomp.dtype)

        rendered_ir, _, _ = rasterizer_ir(
            means3D = means3D,
            means2D = means2D,
            shs = None,
            colors_precomp = ir_precomp,
            opacities = ir_opacity_tensor,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp)

        # 合并两趟渲染为4通道（RGB 3 + IR 1）
        rendered_image = torch.cat([rendered_rgb, rendered_ir], dim=0)
    else:
        if separate_sh:
            rendered_image, radii, depth_image = rasterizer(
                means3D = means3D,
                means2D = means2D,
                dc = dc,
                shs = shs,
                colors_precomp = colors_precomp,
                opacities = opacity,
                scales = scales,
                rotations = rotations,
                cov3D_precomp = cov3D_precomp)
        else:
            rendered_image, radii, depth_image = rasterizer(
                means3D = means3D,
                means2D = means2D,
                shs = shs,
                colors_precomp = colors_precomp,
                opacities = opacity,
                scales = scales,
                rotations = rotations,
                cov3D_precomp = cov3D_precomp)
        
    # Apply exposure to rendered image (training only)
    if use_trained_exp:
        exposure = pc.get_exposure_from_name(viewpoint_camera.image_name)
        # 仅对RGB前三通道应用曝光校正；IR通道保持不变
        if rendered_image.shape[0] >= 3:
            rgb = rendered_image[:3, ...]
            rgb = torch.matmul(rgb.permute(1, 2, 0), exposure[:3, :3]).permute(2, 0, 1) + exposure[:3, 3, None, None]
            if rendered_image.shape[0] > 3:
                # 保持IR通道不变（第4个通道）
                rendered_image = torch.cat([rgb, rendered_image[3:, ...]], dim=0)
            else:
                rendered_image = rgb

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    rendered_image_raw = rendered_image
    rendered_image_clamped = rendered_image_raw.clamp(0, 1)
    out = {
        "render": rendered_image_clamped,
        "render_raw": rendered_image_raw,
        "viewspace_points": screenspace_points,
        "visibility_filter" : (radii > 0).nonzero(),
        "radii": radii,
        "depth" : depth_image
        }
    
    return out
