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
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
import json
from utils.system_utils import mkdir_p
from utils.graphics_utils import BasicPointCloud, fov2focal # <--- 在这里添加 fov2focal
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.general_utils import strip_symmetric, build_scaling_rotation

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
except:
    pass

class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, sh_degree, optimizer_type="default"):
        self.active_sh_degree = 0
        self.optimizer_type = optimizer_type
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        # 新增：IR独立不透明度
        self._opacity_ir = torch.empty(0)
        # 改造：为红外(IR)通道创建独立的SH系数 (改为单通道)
        self._features_ir_dc = torch.empty(0)
        self._features_ir_rest = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
                # --- Mip-Splatting: 在这里添加新属性 ---
        self._max_sampling_rate = torch.empty(0)
        self.smoothing_3d_variance = 0.0
        # --- Mip-Splatting: 添加结束 ---
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._features_ir_dc,
            self._features_ir_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self._opacity_ir,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self._max_sampling_rate, # <--- 新增
        )
    
    def restore(self, model_args, training_args):
        # 兼容旧的checkpoint
        if len(model_args) == 13: # 非常旧的checkpoint（无_max_sampling_rate）
            (self.active_sh_degree, 
            self._xyz, 
            self._features_dc, 
            self._features_rest,
            self._scaling, 
            self._rotation, 
            self._opacity,
            ir_dc, # 临时读取旧的 ir_dc
            self.max_radii2D, 
            xyz_gradient_accum, 
            denom,
            opt_dict, 
            self.spatial_lr_scale) = model_args
            self._max_sampling_rate = torch.ones(self._xyz.shape[0], device="cuda") # 为旧模型初始化
            
            # 从旧的 ir_dc 初始化新的 IR SH 系数（转为单通道灰度）
            if ir_dc.dim() == 2:
                ir_dc = ir_dc.unsqueeze(-1)
            # 如果是3通道，转为灰度
            if ir_dc.shape[1] == 3:
                self._features_ir_dc = (ir_dc[:, 0:1, :] * 0.299 + ir_dc[:, 1:2, :] * 0.587 + ir_dc[:, 2:3, :] * 0.114)
            else:
                self._features_ir_dc = ir_dc
            self._features_ir_rest = torch.zeros((self._features_ir_dc.shape[0], 1, (self.max_sh_degree + 1) ** 2 - 1), device="cuda")

        elif len(model_args) == 14: # 包含 _max_sampling_rate 但无独立IR SH的checkpoint
            (self.active_sh_degree, 
            self._xyz, 
            self._features_dc, 
            self._features_rest,
            self._scaling, 
            self._rotation, 
            self._opacity,
            ir_dc, # 临时读取旧的 ir_dc
            self.max_radii2D, 
            xyz_gradient_accum, 
            denom,
            opt_dict, 
            self.spatial_lr_scale,
            self._max_sampling_rate) = model_args
            
            # 从旧的 ir_dc 初始化新的 IR SH 系数（转为单通道灰度）
            if ir_dc.dim() == 2:
                ir_dc = ir_dc.unsqueeze(-1)
            # 如果是3通道，转为灰度
            if ir_dc.shape[1] == 3:
                self._features_ir_dc = (ir_dc[:, 0:1, :] * 0.299 + ir_dc[:, 1:2, :] * 0.587 + ir_dc[:, 2:3, :] * 0.114)
            else:
                self._features_ir_dc = ir_dc
            self._features_ir_rest = torch.zeros((self._features_ir_dc.shape[0], 1, (self.max_sh_degree + 1) ** 2 - 1), device="cuda")
            # 为旧checkpoint初始化IR不透明度与RGB相同
            self._opacity_ir = nn.Parameter(self._opacity.detach().clone().requires_grad_(True))

        elif len(model_args) == 15: # 最新但尚未包含IR不透明度
            (self.active_sh_degree, 
            self._xyz, 
            self._features_dc, 
            self._features_rest,
            self._features_ir_dc,
            self._features_ir_rest,
            self._scaling, 
            self._rotation, 
            self._opacity,
            self.max_radii2D, 
            xyz_gradient_accum, 
            denom,
            opt_dict, 
            self.spatial_lr_scale,
            self._max_sampling_rate) = model_args

            # 初始化IR不透明度为RGB不透明度
            self._opacity_ir = nn.Parameter(self._opacity.detach().clone().requires_grad_(True))
            # 兼容：如果加载的IR DC是3通道，转为单通道
            if self._features_ir_dc.shape[1] == 3:
                self._features_ir_dc = self._features_ir_dc[:, 0:1, :] * 0.299 + self._features_ir_dc[:, 1:2, :] * 0.587 + self._features_ir_dc[:, 2:3, :] * 0.114
            if self._features_ir_rest.shape[1] == 3:
                self._features_ir_rest = torch.zeros_like(self._features_ir_rest[:, 0:1, :])

        else: # 最新的checkpoint，包含独立的IR SH与IR不透明度
            (self.active_sh_degree, 
            self._xyz, 
            self._features_dc, 
            self._features_rest,
            self._features_ir_dc,
            self._features_ir_rest,
            self._scaling, 
            self._rotation, 
            self._opacity,
            self._opacity_ir,
            self.max_radii2D, 
            xyz_gradient_accum, 
            denom,
            opt_dict, 
            self.spatial_lr_scale,
            self._max_sampling_rate) = model_args
            # 兼容：如果加载的IR DC是3通道，转为单通道
            if self._features_ir_dc.shape[1] == 3:
                self._features_ir_dc = self._features_ir_dc[:, 0:1, :] * 0.299 + self._features_ir_dc[:, 1:2, :] * 0.587 + self._features_ir_dc[:, 2:3, :] * 0.114
            if self._features_ir_rest.shape[1] == 3:
                self._features_ir_rest = torch.zeros_like(self._features_ir_rest[:, 0:1, :])

        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_features_dc(self):
        return self._features_dc
    
    @property
    def get_features_rest(self):
        return self._features_rest
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    @property
    def get_opacity_ir(self):
        return self.opacity_activation(self._opacity_ir)
    
    @property
    def get_features_ir(self):
        features_ir_dc = self._features_ir_dc
        features_ir_rest = self._features_ir_rest
        return torch.cat((features_ir_dc, features_ir_rest), dim=1)

    @property
    def get_exposure(self):
        return self._exposure

    @property
    def get_ir(self):
        # IR强制在[0,1]范围，避免溢出
        return torch.clamp(self._ir_dc, 0.0, 1.0)

    def get_exposure_from_name(self, image_name):
        if self.pretrained_exposures is None:
            return self._exposure[self.exposure_mapping[image_name]]
        else:
            return self.pretrained_exposures[image_name]
    
    def get_covariance(self, scaling_modifier = 1):
        # --- Mip-Splatting: 3D平滑滤波器核心逻辑 ---
        # 原始协方差
        scaling = self.get_scaling
        rotation = self.get_rotation
        L = build_scaling_rotation(scaling_modifier * scaling, rotation)
        raw_covariance = L @ L.transpose(1, 2)
        
        # 如果 self._max_sampling_rate 尚未初始化或尺寸不匹配，则不进行平滑
        if self._max_sampling_rate is None or self._max_sampling_rate.shape[0] != raw_covariance.shape[0]:
            return strip_symmetric(raw_covariance)

        # 计算3D平滑核的方差
        smoothing_term = (self.smoothing_3d_variance / (self._max_sampling_rate.unsqueeze(1) ** 2))
        smoothing_covariance = smoothing_term.repeat(1, 3) * torch.eye(3, device="cuda").unsqueeze(0)
        
        # 两个高斯卷积等价于协方差相加
        smoothed_covariance = raw_covariance + smoothing_covariance
        
        return strip_symmetric(smoothed_covariance)
    @torch.no_grad()
    def update_sampling_rate(self, training_cameras):
        """
        Computes the maximal sampling rate for each Gaussian based on training views.
        """
        if not training_cameras or len(training_cameras) == 0:
            return

        points = self.get_xyz
        all_rates = []

        for cam in training_cameras:
            # --- 核心修正：直接使用 cam.R 和 cam.T ---
            # 将 numpy 的 R, T 转换为 tensor
            R = torch.tensor(cam.R, dtype=torch.float32, device=points.device)
            T = torch.tensor(cam.T, dtype=torch.float32, device=points.device)
            
            # 世界坐标到相机坐标的变换是 p_c = R @ p_w + T
            # 对于 [N, 3] 的点云，需要写成 points @ R.T + T
            points_cam = points @ R.T + T
            
            # 深度是相机坐标系下的 Z 坐标
            depths = points_cam[:, 2]

            # 简单视锥剔除 (只考虑在相机前面的点)
            in_frustum = depths > 0.01

            # 计算焦距 - 兼容 Camera 和 CameraInfo 对象
            if hasattr(cam, 'image_width'):  # Camera 对象
                focal_x = fov2focal(cam.FoVx, cam.image_width)
                focal_y = fov2focal(cam.FoVy, cam.image_height)
            else:  # CameraInfo 对象
                focal_x = fov2focal(cam.FovX, cam.width)
                focal_y = fov2focal(cam.FovY, cam.height)
            focal = (focal_x + focal_y) / 2.0
            
            # 计算采样率 v = f/d
            rates = torch.zeros_like(depths)
            valid_mask = in_frustum & (depths > 1e-6)
            rates[valid_mask] = focal / depths[valid_mask]
            
            all_rates.append(rates)

        if len(all_rates) > 0:
            stacked_rates = torch.stack(all_rates, dim=1)
            max_rates, _ = torch.max(stacked_rates, dim=1)
            self._max_sampling_rate = torch.clamp_min(max_rates, 1e-6) # 防止为0
    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, cam_infos : int, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        # 初始化IR的SH系数（改为单通道）
        # 策略：使用RGB颜色的灰度值作为IR的初始值
        fused_grayscale = (fused_color[:, 0] * 0.299 + fused_color[:, 1] * 0.587 + fused_color[:, 2] * 0.114).unsqueeze(1)
        ir_features = torch.zeros((fused_color.shape[0], 1, (self.max_sh_degree + 1) ** 2)).float().cuda()
        ir_features[:, 0, 0] = fused_grayscale.squeeze() # 使用灰度值初始化IR的DC分量
        
        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))
        opacities_ir = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))
        
        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        # --- Mip-Splatting: 初始化并首次计算采样率 ---
        self._max_sampling_rate = torch.ones(fused_point_cloud.shape[0], device="cuda")
        # 注意：这里的 cam_infos 是 create_from_pcd 的输入参数
        self.update_sampling_rate(cam_infos)
        # --- Mip-Splatting: 添加结束 ---
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        # 设置IR的SH系数为可学习参数（单通道）
        self._features_ir_dc = nn.Parameter(ir_features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_ir_rest = nn.Parameter(ir_features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self._opacity_ir = nn.Parameter(opacities_ir.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self.exposure_mapping = {cam_info.image_name: idx for idx, cam_info in enumerate(cam_infos)}
        self.pretrained_exposures = None
        exposure = torch.eye(3, 4, device="cuda")[None].repeat(len(cam_infos), 1, 1)
        self._exposure = nn.Parameter(exposure.requires_grad_(True))

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
                # --- Mip-Splatting: 设置滤波器方差 ---
        self.smoothing_3d_variance = getattr(training_args, 'smoothing_3d_filter_variance', 0.2)
        # --- Mip-Splatting: 设置结束 ---
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        ir_opacity_lr_mult = max(getattr(training_args, 'ir_opacity_lr_mult', 1.5), 0.0)
        ir_feature_dc_lr_mult = max(getattr(training_args, 'ir_feature_dc_lr_mult', 2.5), 0.0)
        ir_feature_rest_lr_mult = max(getattr(training_args, 'ir_feature_rest_lr_mult', 2.0), 0.0)

        ir_opacity_lr = training_args.opacity_lr * ir_opacity_lr_mult
        ir_feature_dc_lr = training_args.feature_lr * ir_feature_dc_lr_mult
        ir_feature_rest_lr = (training_args.feature_lr / 20.0) * ir_feature_rest_lr_mult

        l = [
            {"params": [self._xyz], "lr": training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz", "initial_lr": training_args.position_lr_init * self.spatial_lr_scale},
            {"params": [self._features_dc], "lr": training_args.feature_lr, "name": "f_dc", "initial_lr": training_args.feature_lr},
            {"params": [self._features_rest], "lr": training_args.feature_lr / 20.0, "name": "f_rest", "initial_lr": training_args.feature_lr / 20.0},
            {"params": [self._opacity], "lr": training_args.opacity_lr, "name": "opacity", "initial_lr": training_args.opacity_lr},
            {"params": [self._opacity_ir], "lr": ir_opacity_lr, "name": "opacity_ir", "initial_lr": ir_opacity_lr},
            {"params": [self._scaling], "lr": training_args.scaling_lr, "name": "scaling", "initial_lr": training_args.scaling_lr},
            {"params": [self._rotation], "lr": training_args.rotation_lr, "name": "rotation", "initial_lr": training_args.rotation_lr},
            # IR特征与不透明度独立学习率
            {"params": [self._features_ir_dc], "lr": ir_feature_dc_lr, "name": "f_ir_dc", "initial_lr": ir_feature_dc_lr},
            {"params": [self._features_ir_rest], "lr": ir_feature_rest_lr, "name": "f_ir_rest", "initial_lr": ir_feature_rest_lr}
        ]

        if self.optimizer_type == "default":
            self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        elif self.optimizer_type == "sparse_adam":
            try:
                self.optimizer = SparseGaussianAdam(l, lr=0.0, eps=1e-15)
            except:
                # A special version of the rasterizer is required to enable sparse adam
                self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        self.exposure_optimizer = torch.optim.Adam([self._exposure])

        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)
        
        self.exposure_scheduler_args = get_expon_lr_func(training_args.exposure_lr_init, training_args.exposure_lr_final,
                                                        lr_delay_steps=training_args.exposure_lr_delay_steps,
                                                        lr_delay_mult=training_args.exposure_lr_delay_mult,
                                                        max_steps=training_args.iterations)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        if self.pretrained_exposures is None:
            for param_group in self.exposure_optimizer.param_groups:
                param_group['lr'] = self.exposure_scheduler_args(iteration)

        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        l.append('opacity_ir')
        # 新增：保存IR的SH系数（单通道）
        for i in range(self._features_ir_dc.shape[1]*self._features_ir_dc.shape[2]):
            l.append('f_ir_dc_{}'.format(i))
        for i in range(self._features_ir_rest.shape[1]*self._features_ir_rest.shape[2]):
            l.append('f_ir_rest_{}'.format(i))
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        opacities_ir = self._opacity_ir.detach().cpu().numpy()
        f_ir_dc = self._features_ir_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_ir_rest = self._features_ir_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, opacities_ir, f_ir_dc, f_ir_rest, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def reset_opacity(self):
        opacities_new = self.inverse_opacity_activation(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]
        # 同步重置IR不透明度
        opacities_ir_new = self.inverse_opacity_activation(torch.min(self.get_opacity_ir, torch.ones_like(self.get_opacity_ir)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_ir_new, "opacity_ir")
        self._opacity_ir = optimizable_tensors["opacity_ir"]

    def load_ply(self, path, use_train_test_exp = False):
        plydata = PlyData.read(path)
        if use_train_test_exp:
            exposure_file = os.path.join(os.path.dirname(path), os.pardir, os.pardir, "exposure.json")
            if os.path.exists(exposure_file):
                with open(exposure_file, "r") as f:
                    exposures = json.load(f)
                self.pretrained_exposures = {image_name: torch.FloatTensor(exposures[image_name]).requires_grad_(False).cuda() for image_name in exposures}
                print(f"Pretrained exposures loaded.")
            else:
                print(f"No exposure to be loaded at {exposure_file}")
                self.pretrained_exposures = None

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]
        # 兼容：若存在独立的IR不透明度字段则读取，否则复制RGB不透明度
        try:
            opacities_ir = np.asarray(plydata.elements[0]["opacity_ir"])[..., np.newaxis]
        except Exception:
            opacities_ir = opacities.copy()
        
        # 兼容旧版：如果PLY文件中没有IR SH系数，则初始化
        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        # 加载IR DC系数（改为单通道）
        features_ir_dc = np.zeros((xyz.shape[0], 1, 1))
        try:
            # 优先读取单通道
            f_ir_dc_0 = np.asarray(plydata.elements[0]["f_ir_dc_0"])
            if "f_ir_dc_1" in plydata.elements[0].properties and "f_ir_dc_2" in plydata.elements[0].properties:
                 # 如果是3通道PLY，转为灰度
                f_ir_dc_1 = np.asarray(plydata.elements[0]["f_ir_dc_1"])
                f_ir_dc_2 = np.asarray(plydata.elements[0]["f_ir_dc_2"])
                features_ir_dc[:, 0, 0] = (f_ir_dc_0 * 0.299 + f_ir_dc_1 * 0.587 + f_ir_dc_2 * 0.114)
            else:
                features_ir_dc[:, 0, 0] = f_ir_dc_0
        except:
             # 如果不存在，则用RGB的灰度值初始化
            features_ir_dc[:, 0, 0] = (features_dc[:, 0, 0] * 0.299 + features_dc[:, 1, 0] * 0.587 + features_dc[:, 2, 0] * 0.114)

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        # 加载IR的f_rest（改为单通道）
        features_ir_extra = np.zeros((xyz.shape[0], 1, (self.max_sh_degree + 1) ** 2 - 1))
        extra_f_ir_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_ir_rest_")]
        extra_f_ir_names = sorted(extra_f_ir_names, key = lambda x: int(x.split('_')[-1]))

        if extra_f_ir_names: # 如果存在
            expected_single = (self.max_sh_degree + 1) ** 2 - 1
            expected_triple = 3 * expected_single
            
            # 如果PLY是3通道，只取第一通道（或取平均）
            if len(extra_f_ir_names) == expected_triple:
                temp_ir_extra = np.zeros((xyz.shape[0], len(extra_f_ir_names)))
                for idx, attr_name in enumerate(extra_f_ir_names):
                    temp_ir_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
                temp_ir_extra = temp_ir_extra.reshape((temp_ir_extra.shape[0], 3, expected_single))
                features_ir_extra = np.mean(temp_ir_extra, axis=1, keepdims=True) # 取平均转为单通道
            elif len(extra_f_ir_names) == expected_single:
                for idx, attr_name in enumerate(extra_f_ir_names):
                    features_ir_extra[:, 0, idx] = np.asarray(plydata.elements[0][attr_name])
        # 如果不存在，则保持为0

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._opacity_ir = nn.Parameter(torch.tensor(opacities_ir, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_ir_dc = nn.Parameter(torch.tensor(features_ir_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_ir_rest = nn.Parameter(torch.tensor(features_ir_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._opacity_ir = optimizable_tensors["opacity_ir"]
        self._features_ir_dc = optimizable_tensors["f_ir_dc"]
        self._features_ir_rest = optimizable_tensors["f_ir_rest"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        # --- Mip-Splatting: 剪枝采样率 ---
        if self._max_sampling_rate.shape[0] == valid_points_mask.shape[0]:
             self._max_sampling_rate = self._max_sampling_rate[valid_points_mask]
        # --- Mip-Splatting: 添加结束 ---
        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        self.tmp_radii = self.tmp_radii[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_opacities_ir, new_features_ir_dc, new_features_ir_rest, new_scaling, new_rotation, new_tmp_radii, new_max_sampling_rate):
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "opacity_ir": new_opacities_ir,
        "f_ir_dc": new_features_ir_dc,
        "f_ir_rest": new_features_ir_rest,
        "scaling" : new_scaling,
        "rotation" : new_rotation}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._opacity_ir = optimizable_tensors["opacity_ir"]
        self._features_ir_dc = optimizable_tensors["f_ir_dc"]
        self._features_ir_rest = optimizable_tensors["f_ir_rest"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        # --- Mip-Splatting: 拼接采样率 ---
        self._max_sampling_rate = torch.cat((self._max_sampling_rate, new_max_sampling_rate), dim=0)
        # --- Mip-Splatting: 添加结束 ---
        self.tmp_radii = torch.cat((self.tmp_radii, new_tmp_radii))
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)

        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        means =torch.zeros((stds.size(0), 3),device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
        new_opacity_ir = self._opacity_ir[selected_pts_mask].repeat(N,1)
        new_features_ir_dc = self._features_ir_dc[selected_pts_mask].repeat(N,1,1)
        new_features_ir_rest = self._features_ir_rest[selected_pts_mask].repeat(N,1,1)
        new_tmp_radii = self.tmp_radii[selected_pts_mask].repeat(N)
        # --- Mip-Splatting: 继承采样率 ---
        new_max_sampling_rate = self._max_sampling_rate[selected_pts_mask].repeat(N)

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_opacity_ir, new_features_ir_dc, new_features_ir_rest, new_scaling, new_rotation, new_tmp_radii, new_max_sampling_rate) # <--- 传入新参数

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_opacities_ir = self._opacity_ir[selected_pts_mask]
        new_features_ir_dc = self._features_ir_dc[selected_pts_mask]
        new_features_ir_rest = self._features_ir_rest[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        new_tmp_radii = self.tmp_radii[selected_pts_mask]
        # --- Mip-Splatting: 继承采样率 ---
        new_max_sampling_rate = self._max_sampling_rate[selected_pts_mask]

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_opacities_ir, new_features_ir_dc, new_features_ir_rest, new_scaling, new_rotation, new_tmp_radii, new_max_sampling_rate) # <--- 传入新参数

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, radii):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.tmp_radii = radii
        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        # 同时考虑RGB与IR的不透明度：仅当两者都很小才剪枝
        if hasattr(self, 'get_opacity_ir'):
            min_both = torch.min(self.get_opacity, self.get_opacity_ir)
            prune_mask = (min_both < min_opacity).squeeze()
        else:
            prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)
        tmp_radii = self.tmp_radii
        self.tmp_radii = None

        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1
