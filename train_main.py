# -*- encoding: utf-8 -*-
"""
# Author: Machenike
# Created on: 2025/12/27
"""
import os
import sys
import traci
import pandas as pd
import xml.etree.ElementTree as ET
from datetime import datetime
import json
from openpyxl.styles import Font, Alignment, PatternFill
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque


# DQN模型定义
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


# 经验回放缓冲区
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones)

    def __len__(self):
        return len(self.buffer)


class SUMOCompetitionFramework:
    """
    SUMO竞赛数据收集框架

    框架结构:
    1. 环境初始化 (parse_config, parse_routes, initialize_environment)
    2. 控制算法实现 (apply_control_algorithm - 参赛者自定义)
    3. 数据收集与统计 (collect_step_data, save_to_excel)
    """

    def __init__(self, sumo_cfg_path):
        self.sumo_cfg_path = sumo_cfg_path
        self.routes_file = None
        self.net_file = None

        # 数据存储
        self.vehicle_data = []  # 车辆级数据
        self.step_data = []  # 时间步级数据
        self.route_data = {}  # 车辆路径数据
        self.vehicle_od_data = {}  # 车辆OD信息存储

        # 累计统计
        self.cumulative_departed = 0  # 累计出发车辆数
        self.cumulative_arrived = 0  # 累计到达车辆数
        self.all_departed_vehicles = set()  # 所有出发过的车辆
        self.all_arrived_vehicles = set()  # 所有到达过的车辆

        # 红绿灯监控
        self.traffic_lights = ['J5', 'J14', 'J15', 'J17']  # 可修改
        self.available_traffic_lights = []  # 实际可用的红绿灯

        # 仿真参数
        self.flow_rate = 0
        self.simulation_time = 0
        self.step_length = 1.0
        self.total_demand = 0  # 理论总需求

        # DQN训练参数
        self.state_size = 6  # 状态维度：智能车速度、位置、前车距离、后车距离、当前边缘ID编码、红绿灯状态
        self.action_size = 5  # 动作：-2, -1, 0, +1, +2 m/s的速度调整
        self.gamma = 0.95  # 折扣因子
        self.epsilon = 1.0  # 探索率
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        self.batch_size = 32
        self.memory = ReplayBuffer(10000)

        # 初始化DQN模型
        self.model = DQN(self.state_size, self.action_size)
        self.target_model = DQN(self.state_size, self.action_size)
        self.target_model.load_state_dict(self.model.state_dict())
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.criterion = nn.MSELoss()

        # 智能网联车标识（假设类型为'CV'）
        self.cv_type = 'CV'
        self.episode = 0
        self.total_reward = 0


        print("=" * 70)
        print("SUMO竞赛数据收集框架")
        print("=" * 70)
        print("框架结构:")
        print("  第一部分: 环境初始化 (Baseline环境)")
        print("  第二部分: 控制算法 (参赛者自定义)")
        print("  第三部分: 数据统计与保存")
        print("=" * 70)

    # ========================================================================
    # 第一部分: 环境初始化 (Baseline环境)
    # ========================================================================

    def parse_config(self):
        """解析SUMO配置文件"""
        print("\n[第一部分] 正在初始化Baseline环境...")

        tree = ET.parse(self.sumo_cfg_path)
        root = tree.getroot()

        config_dir = os.path.dirname(self.sumo_cfg_path)

        # 获取路网和路径文件
        for input_elem in root.findall('.//input'):
            net_file = input_elem.find('net-file')
            if net_file is not None:
                net_file_path = net_file.get('value')
                if not os.path.isabs(net_file_path):
                    net_file_path = os.path.join(config_dir, net_file_path)
                self.net_file = net_file_path

            route_files = input_elem.find('route-files')
            if route_files is not None:
                route_file_path = route_files.get('value')
                if not os.path.isabs(route_file_path):
                    route_file_path = os.path.join(config_dir, route_file_path)
                self.routes_file = route_file_path

        # 获取时间步长
        time_step = root.find('.//step-length')
        if time_step is not None:
            self.step_length = float(time_step.get('value', 1.0))

        print(f"✓ 配置解析完成:")
        print(f"  - 网络文件: {self.net_file}")
        print(f"  - 路径文件: {self.routes_file}")
        print(f"  - 时间步长: {self.step_length}s")

    def parse_routes(self):
        """解析路径文件，计算车流量和总需求"""
        if not self.routes_file or not os.path.exists(self.routes_file):
            print("⚠️  路径文件不存在，无法计算理论需求")
            return

        try:
            tree = ET.parse(self.routes_file)
            root = tree.getroot()

            total_vehs_per_hour = 0
            max_end_time = 0
            total_demand = 0

            # 计算总需求
            for flow in root.findall('flow'):
                vehs_per_hour = float(flow.get('vehsPerHour', 0))
                begin_time = float(flow.get('begin', 0))
                end_time = float(flow.get('end', 0))

                duration_hours = (end_time - begin_time) / 3600.0
                flow_demand = vehs_per_hour * duration_hours
                total_demand += flow_demand

                total_vehs_per_hour += vehs_per_hour
                max_end_time = max(max_end_time, end_time)

            # 计算单独的trip数量
            trip_count = len(root.findall('trip'))
            total_demand += trip_count

            self.simulation_time = max_end_time
            self.flow_rate = total_vehs_per_hour / 3600.0
            self.total_demand = total_demand

            print(f"✓ 交通需求分析:")
            print(f"  - 流量率: {self.flow_rate:.4f} veh/s")
            print(f"  - 仿真时长: {self.simulation_time:.2f} s")
            print(f"  - 理论总需求: {self.total_demand:.0f} 车辆")
            print(f"  - 单独trip数量: {trip_count}")

        except Exception as e:
            print(f"❌ 路径文件解析失败: {e}")

    def initialize_traffic_lights(self):
        """初始化红绿灯监控"""
        try:
            all_tls = traci.trafficlight.getIDList()

            for tl_id in self.traffic_lights:
                if tl_id in all_tls:
                    self.available_traffic_lights.append(tl_id)
                else:
                    print(f"⚠️  红绿灯 {tl_id} 不存在于当前网络中")

            print(f"✓ 红绿灯监控设置:")
            print(f"  - 目标红绿灯: {self.traffic_lights}")
            print(f"  - 可用红绿灯: {self.available_traffic_lights}")
            print(f"  - 全部红绿灯: {list(all_tls)}")

        except Exception as e:
            print(f"❌ 红绿灯初始化失败: {e}")
            self.available_traffic_lights = []

    def initialize_environment(self, use_gui=True, max_steps=1000):
        """初始化SUMO仿真环境"""
        print("\n[第一部分] 正在启动SUMO仿真...")

        # 解析配置
        self.parse_config()
        self.parse_routes()

        # 启动SUMO
        sumo_binary = "sumo-gui" if use_gui else "sumo"
        sumo_cmd = [
            sumo_binary,
            "-c", self.sumo_cfg_path,
            "--no-warnings", "true",
            "--duration-log.statistics", "true"
        ]

        try:
            traci.start(sumo_cmd)
            print(f"✓ SUMO启动成功 (模式: {'GUI' if use_gui else 'CLI'})")
        except Exception as e:
            print(f"❌ SUMO启动失败: {e}")
            return False

        # 初始化红绿灯
        self.initialize_traffic_lights()

        print("✓ Baseline环境初始化完成!\n")
        return True

    # ========================================================================
    # 第二部分: 控制算法实现 (参赛者自定义)
    # ========================================================================

    def get_state(self, veh_id):
        """提取单个智能车的状态特征"""
        try:
            # 车辆自身状态
            speed = traci.vehicle.getSpeed(veh_id)
            pos = traci.vehicle.getLanePosition(veh_id)
            edge_id = traci.vehicle.getRoadID(veh_id)
            edge_index = hash(edge_id) % 10  # 简单编码边缘ID

            # 周围车辆状态（前车距离、后车距离）
            leader = traci.vehicle.getLeader(veh_id, 100)  # 100米内前车
            follower = traci.vehicle.getFollower(veh_id, 100)  # 100米内后车
            leader_dist = leader[1] if leader else 100.0
            follower_dist = follower[1] if follower else 100.0

            # 红绿灯状态（简化为0-1编码）
            tl_state = 0
            for tl_id in self.available_traffic_lights:
                if traci.trafficlight.getRedYellowGreenState(tl_id) == 'G':
                    tl_state = 1

            # 标准化状态
            state = np.array([
                speed / 20,  # 最大速度假设20m/s
                pos / 1000,  # 路径长度假设1000m
                leader_dist / 100,
                follower_dist / 100,
                edge_index / 10,
                tl_state
            ])
            return state
        except:
            return np.zeros(self.state_size)

    def calculate_reward(self, veh_id, prev_speed):
        """计算单步奖励（基于速度提升和避免碰撞）"""
        try:
            current_speed = traci.vehicle.getSpeed(veh_id)
            leader = traci.vehicle.getLeader(veh_id, 10)  # 10米内有车则可能碰撞
            collision_penalty = -50 if leader else 0  # 碰撞惩罚
            speed_reward = (current_speed - prev_speed) * 2  # 速度提升奖励
            efficiency_reward = current_speed / 2  # 基础速度奖励
            return speed_reward + efficiency_reward + collision_penalty
        except:
            return -10  # 异常惩罚

    def select_action(self, state):
        """基于ε-贪婪策略选择动作"""
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)  # 探索：随机动作
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state_tensor)
        return torch.argmax(q_values).item()  # 利用：最优动作

    def replay(self):
        """经验回放更新模型"""
        if len(self.memory) < self.batch_size:
            return
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)

        # 当前Q值
        current_q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        # 目标Q值
        next_q = self.target_model(next_states).max(1)[0]
        target_q = rewards + (self.gamma * next_q * (1 - dones))

        # 计算损失并更新
        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target_model(self):
        """同步目标网络"""
        self.target_model.load_state_dict(self.model.state_dict())

    def apply_control_algorithm(self, step):
        """
        应用控制优化算法 - 参赛者在此实现自己的算法

        参数:
            step: 当前仿真步数

        示例算法:
            - 自适应信号灯控制
            - 动态路径规划
            - 车辆速度控制
            - 交通流优化

        可用的TraCI函数示例:
            - traci.trafficlight.setPhase(tl_id, phase_index)
            - traci.trafficlight.setPhaseDuration(tl_id, duration)
            - traci.vehicle.setSpeed(veh_id, speed)
            - traci.vehicle.setRoute(veh_id, edge_list)
        """

        # ============================================================
        # 参赛者代码区域开始
        # ============================================================

        # 示例1: 简单的固定相位时长控制
        # for tl_id in self.available_traffic_lights:
        #     current_phase = traci.trafficlight.getPhase(tl_id)
        #     # 设置固定相位时长为30秒
        #     traci.trafficlight.setPhaseDuration(tl_id, 30)

        # 示例2: 基于车辆数的自适应信号灯
        # for tl_id in self.available_traffic_lights:
        #     # 获取信号灯控制的车道
        #     controlled_lanes = traci.trafficlight.getControlledLanes(tl_id)
        #     vehicle_count = sum(traci.lane.getLastStepVehicleNumber(lane)
        #                        for lane in controlled_lanes)
        #
        #     # 根据车辆数动态调整相位
        #     if vehicle_count > 10:
        #         traci.trafficlight.setPhaseDuration(tl_id, 45)
        #     else:
        #         traci.trafficlight.setPhaseDuration(tl_id, 20)

        # 示例3: 车辆速度控制
        # vehicle_ids = traci.vehicle.getIDList()
        # for veh_id in vehicle_ids:
        #     current_speed = traci.vehicle.getSpeed(veh_id)
        #     edge_id = traci.vehicle.getRoadID(veh_id)
        #     # 实现自定义的速度控制逻辑

        # ============================================================
        # 参赛者代码区域结束
        # ============================================================

        # 获取所有智能网联车（类型为CV）
        all_vehicles = traci.vehicle.getIDList()
        cv_vehicles = [v for v in all_vehicles if traci.vehicle.getTypeID(v) == self.cv_type]

        for veh_id in cv_vehicles:
            # 提取状态
            state = self.get_state(veh_id)
            # 选择动作
            action_idx = self.select_action(state)
            speed_delta = (action_idx - 2)  # 动作映射：0→-2, 1→-1, 2→0, 3→+1, 4→+2
            prev_speed = traci.vehicle.getSpeed(veh_id)
            new_speed = max(0, min(prev_speed + speed_delta, traci.vehicle.getMaxSpeed(veh_id)))  # 限制速度范围

            # 执行动作
            traci.vehicle.setSpeed(veh_id, new_speed)

            # 计算奖励
            reward = self.calculate_reward(veh_id, prev_speed)
            self.total_reward += reward

            # 提取下一状态
            next_state = self.get_state(veh_id)
            done = False  # 单步不结束，持续训练

            # 存储经验
            self.memory.add(state, action_idx, reward, next_state, done)

        # 经验回放更新模型
        self.replay()

        # 衰减探索率
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    # ========================================================================
    # 第三部分: 数据收集与统计
    # ========================================================================

    def get_traffic_light_states(self):
        """获取红绿灯状态"""
        tl_states = {}

        for tl_id in self.available_traffic_lights:
            try:
                state = traci.trafficlight.getRedYellowGreenState(tl_id)
                phase = traci.trafficlight.getPhase(tl_id)
                remaining_time = traci.trafficlight.getNextSwitch(tl_id) - traci.simulation.getTime()

                tl_states[f'{tl_id}_state'] = state
                tl_states[f'{tl_id}_phase'] = phase
                tl_states[f'{tl_id}_remaining_time'] = remaining_time

            except Exception as e:
                tl_states[f'{tl_id}_state'] = 'unknown'
                tl_states[f'{tl_id}_phase'] = -1
                tl_states[f'{tl_id}_remaining_time'] = -1

        return tl_states

    def get_vehicle_od(self, veh_id):
        """获取车辆OD信息"""
        if veh_id in self.vehicle_od_data:
            return self.vehicle_od_data[veh_id]

        try:
            route = traci.vehicle.getRoute(veh_id)
            if len(route) >= 2:
                origin = route[0]
                destination = route[-1]
            elif len(route) == 1:
                origin = route[0]
                destination = route[0]
            else:
                origin = "unknown"
                destination = "unknown"

            od_info = {
                'origin': origin,
                'destination': destination,
                'route_length': len(route)
            }

            self.vehicle_od_data[veh_id] = od_info
            return od_info

        except:
            od_info = {
                'origin': "unknown",
                'destination': "unknown",
                'route_length': 0
            }
            self.vehicle_od_data[veh_id] = od_info
            return od_info

    def get_route_length(self, edges):
        """计算路径总长度"""
        total_length = 0
        for edge_id in edges:
            try:
                edge_length = traci.edge.getLength(edge_id)
                total_length += edge_length
            except:
                try:
                    lane_id = f"{edge_id}_0"
                    edge_length = traci.lane.getLength(lane_id)
                    total_length += edge_length
                except:
                    total_length += 100
        return total_length

    def calculate_traveled_distance(self, veh_id, route_info):
        """计算车辆已行驶距离"""
        try:
            current_edge = traci.vehicle.getRoadID(veh_id)
            current_position = traci.vehicle.getLanePosition(veh_id)
            route_edges = route_info['route_edges']

            traveled = 0
            for edge in route_edges:
                if edge == current_edge:
                    traveled += current_position
                    break
                else:
                    try:
                        edge_length = traci.edge.getLength(edge)
                        traveled += edge_length
                    except:
                        traveled += 100

            return min(traveled, route_info['route_length'])
        except:
            return 0

    def collect_step_data(self, step):
        """收集每个时间步的数据"""
        current_time = step * self.step_length

        # 获取当前活跃车辆
        current_vehicle_ids = set(traci.vehicle.getIDList())

        # 更新累计统计
        current_arrived_ids = set(traci.simulation.getArrivedIDList())
        current_departed_ids = set(traci.simulation.getDepartedIDList())

        new_arrivals = current_arrived_ids - self.all_arrived_vehicles
        self.all_arrived_vehicles.update(new_arrivals)
        self.cumulative_arrived = len(self.all_arrived_vehicles)

        new_departures = current_departed_ids - self.all_departed_vehicles
        self.all_departed_vehicles.update(new_departures)
        self.cumulative_departed = len(self.all_departed_vehicles)

        # 获取红绿灯状态
        traffic_light_states = self.get_traffic_light_states()

        # 记录时间步级数据
        step_record = {
            'step': step,
            'time': current_time,
            'active_vehicles': len(current_vehicle_ids),
            'arrived_vehicles': self.cumulative_arrived,
            'departed_vehicles': self.cumulative_departed,
            'current_arrivals': len(new_arrivals),
            'current_departures': len(new_departures)
        }
        step_record.update(traffic_light_states)
        self.step_data.append(step_record)

        # 收集车辆级数据
        for veh_id in current_vehicle_ids:
            try:
                speed = traci.vehicle.getSpeed(veh_id)
                position = traci.vehicle.getLanePosition(veh_id)
                edge_id = traci.vehicle.getRoadID(veh_id)
                route_index = traci.vehicle.getRouteIndex(veh_id)

                od_info = self.get_vehicle_od(veh_id)

                if veh_id not in self.route_data:
                    route_edges = traci.vehicle.getRoute(veh_id)
                    route_length = self.get_route_length(route_edges)
                    self.route_data[veh_id] = {
                        'route_edges': route_edges,
                        'route_length': route_length
                    }

                route_info = self.route_data[veh_id]
                traveled_distance = self.calculate_traveled_distance(veh_id, route_info)
                completion_rate = min(traveled_distance / max(route_info['route_length'], 1), 1.0)

                vehicle_record = {
                    'step': step,
                    'time': current_time,
                    'vehicle_id': veh_id,
                    'speed': speed,
                    'position': position,
                    'edge_id': edge_id,
                    'route_index': route_index,
                    'traveled_distance': traveled_distance,
                    'route_length': route_info['route_length'],
                    'completion_rate': completion_rate,
                    'origin': od_info['origin'],
                    'destination': od_info['destination'],
                    'route_edges_count': od_info['route_length']
                }
                self.vehicle_data.append(vehicle_record)

            except Exception as e:
                continue

        # 进度报告
        if step % 100 == 0:
            print(f"[步骤 {step}] 活跃: {len(current_vehicle_ids)}, "
                  f"累计出发: {self.cumulative_departed}, "
                  f"累计到达: {self.cumulative_arrived}")

    def save_to_excel(self, output_dir="competition_results"):
        """保存数据到Excel文件 - 替代原来的save_to_csv方法"""
        print(f"\n[第三部分] 正在保存优化后的仿真数据到Excel...")

        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 生成Excel文件名
        excel_file = os.path.join(output_dir, f"submit.xlsx")

        # 准备仿真参数
        params = {
            'flow_rate': self.flow_rate,
            'simulation_time': self.simulation_time,
            'step_length': self.step_length,
            'total_steps': len(self.step_data),
            'total_demand': self.total_demand,
            'final_departed': self.cumulative_departed,
            'final_arrived': self.cumulative_arrived,
            'unique_vehicles': len(self.route_data),
            'monitored_traffic_lights': self.traffic_lights,
            'available_traffic_lights': self.available_traffic_lights,
            'collection_timestamp': timestamp
        }

        # 创建Excel写入器
        with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:

            # 1. 写入数据汇总 Sheet
            print(f"✓ 正在创建数据汇总...")
            summary_data = [
                {'指标': '理论总需求', '数值': f"{params['total_demand']:.0f} 车辆"},
                {'指标': '实际累计出发', '数值': f"{params['final_departed']} 车辆"},
                {'指标': '实际累计到达', '数值': f"{params['final_arrived']} 车辆"},
                {'指标': '唯一车辆数', '数值': f"{params['unique_vehicles']} 车辆"},
                {'指标': '总时间步数', '数值': params['total_steps']},
                {'指标': '仿真时长', '数值': f"{params['simulation_time']:.2f} 秒"},
                {'指标': '流量率', '数值': f"{params['flow_rate']:.4f} veh/s"},
                {'指标': '时间步长', '数值': f"{params['step_length']:.2f} 秒"},
                {'指标': '监控红绿灯', '数值': ', '.join(params['available_traffic_lights'])},
                {'指标': '数据收集时间', '数值': timestamp}
            ]

            summary_df = pd.DataFrame(summary_data)
            summary_df.to_excel(writer, sheet_name='数据汇总', index=False)

            # 格式化汇总sheet
            worksheet = writer.sheets['数据汇总']
            worksheet.column_dimensions['A'].width = 25
            worksheet.column_dimensions['B'].width = 40

            for cell in worksheet[1]:
                cell.font = Font(bold=True, size=11, color="FFFFFF")
                cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                cell.alignment = Alignment(horizontal='center', vertical='center')

            # 2. 写入仿真参数 Sheet
            print(f"✓ 正在写入仿真参数...")
            params_data = []
            for key, value in params.items():
                if isinstance(value, list):
                    value = ', '.join(map(str, value))
                params_data.append({'参数名称': key, '参数值': str(value)})

            params_df = pd.DataFrame(params_data)
            params_df.to_excel(writer, sheet_name='仿真参数', index=False)

            # 格式化参数sheet
            worksheet = writer.sheets['仿真参数']
            worksheet.column_dimensions['A'].width = 30
            worksheet.column_dimensions['B'].width = 50

            for cell in worksheet[1]:
                cell.font = Font(bold=True, size=11, color="FFFFFF")
                cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                cell.alignment = Alignment(horizontal='center', vertical='center')

            # 3. 写入时间步数据 Sheet
            if self.step_data:
                print(f"✓ 正在写入时间步数据...")
                step_df = pd.DataFrame(self.step_data)
                step_df.to_excel(writer, sheet_name='时间步数据', index=False)

                # 格式化
                worksheet = writer.sheets['时间步数据']
                for cell in worksheet[1]:
                    cell.font = Font(bold=True, size=11, color="FFFFFF")
                    cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                    cell.alignment = Alignment(horizontal='center', vertical='center')

                print(f"  - 记录数: {len(step_df):,}")

                tl_columns = [col for col in step_df.columns if
                              any(tl_id in col for tl_id in self.available_traffic_lights)]
                if tl_columns:
                    print(f"  - 红绿灯数据列: {len(tl_columns)}")

            # 4. 写入车辆数据 Sheet
            if self.vehicle_data:
                print(f"✓ 正在写入车辆数据...")
                vehicle_df = pd.DataFrame(self.vehicle_data)
                vehicle_df.to_excel(writer, sheet_name='车辆数据', index=False)

                # 格式化
                worksheet = writer.sheets['车辆数据']
                for cell in worksheet[1]:
                    cell.font = Font(bold=True, size=11, color="FFFFFF")
                    cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                    cell.alignment = Alignment(horizontal='center', vertical='center')

                print(f"  - 记录数: {len(vehicle_df):,}")
                print(f"  - 唯一车辆: {vehicle_df['vehicle_id'].nunique()}")

                if 'origin' in vehicle_df.columns:
                    unique_od_pairs = vehicle_df.groupby('vehicle_id')[['origin', 'destination']].first()
                    print(f"  - 唯一OD对: {len(unique_od_pairs.drop_duplicates())}")

        # 数据统计报告
        print(f"\n{'=' * 70}")
        print(f"数据收集统计报告")
        print(f"{'=' * 70}")
        print(f"理论总需求:     {self.total_demand:.0f} 车辆")
        print(f"实际累计出发:   {self.cumulative_departed} 车辆")
        print(f"实际累计到达:   {self.cumulative_arrived} 车辆")
        print(f"{'=' * 70}")
        print(f"\n✅ Excel文件已保存: {excel_file}")
        print(f"\nExcel包含以下sheets:")
        print(f"  1. 数据汇总 - 关键指标统计")
        print(f"  2. 仿真参数 - 完整的仿真配置参数")
        print(f"  3. 时间步数据 - 每个时间步的系统状态")
        print(f"  4. 车辆数据 - 每辆车每个时间步的详细数据")

        return {'excel_file': excel_file}

    def run(self, max_steps=3600, use_gui=True):
        """运行完整的仿真流程"""
        print("\n开始运行SUMO竞赛仿真框架...")
        print(f"最大步数: {max_steps}\n")

        # 第一部分: 初始化Baseline环境
        if not self.initialize_environment(use_gui=use_gui, max_steps=max_steps):
            print("❌ 环境初始化失败")
            return False

        # 仿真主循环
        print(f"\n{'=' * 70}")
        print("[第二部分] 开始运行控制算法...")
        print(f"{'=' * 70}\n")

        step = 0
        try:
            while step < max_steps:
                # 执行仿真步
                traci.simulationStep()

                # 第二部分: 应用控制算法
                self.apply_control_algorithm(step)

                # 第三部分: 收集数据
                self.collect_step_data(step)

                step += 1

                # 检查仿真是否结束
                if traci.simulation.getMinExpectedNumber() <= 0 and step > 100:
                    print(f"\n仿真自然结束于步骤 {step}")
                    break

        except Exception as e:
            print(f"\n❌ 仿真过程中发生错误: {e}")
            import traceback
            traceback.print_exc()

        finally:
            traci.close()

        # 第三部分: 保存数据到Excel
        print(f"\n{'=' * 70}")
        result = self.save_to_excel()

        print(f"\n✅ 仿真完成!")
        print(f"\n可使用此Excel文件进行评测提交: {result['excel_file']}")

        return True

    def collect_step_data(self, step):
        """继承官方数据收集，新增训练日志"""
        # 复制官方collect_step_data逻辑
        # （此处省略，实际使用时需复制官方对应方法）

        # 每100步打印训练进度
        if step % 100 == 0 and step > 0:
            print(f"[训练] 步数: {step}, 总奖励: {self.total_reward:.2f}, ε: {self.epsilon:.3f}")

    def save_model(self, path="dqn_model.pth"):
        """保存训练好的模型"""
        torch.save(self.model.state_dict(), path)
        print(f"模型已保存至 {path}")

    def run_training(self, episodes=100, use_gui=False):
        """运行多轮训练"""
        for episode in range(episodes):
            self.episode = episode
            self.total_reward = 0
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)  # 每轮衰减探索率

            # 初始化仿真
            if not self.initialize_environment(use_gui=use_gui):
                break

            # 运行仿真
            step = 0
            max_steps = int(self.simulation_time / self.step_length) + 1000
            while step < max_steps and traci.simulation.getMinExpectedNumber() > 0:
                traci.simulationStep()
                self.apply_control_algorithm(step)
                self.collect_step_data(step)
                step += 1

            # 每10轮更新目标网络并保存模型
            if episode % 10 == 0:
                self.update_target_model()
                self.save_model(f"dqn_model_ep{episode}.pth")

            print(f"[训练结束] 轮次: {episode}, 总奖励: {self.total_reward:.2f}")
            traci.close()


if __name__ == "__main__":
    sumo_cfg = "D:\PyWorkSpace\仿真环境-初赛\sumo.sumocfg"  # 替换为实际配置文件路径
    framework = SUMOCompetitionFramework(sumo_cfg)
    framework.run_training(episodes=50, use_gui=False)  # 训练50轮，关闭GUI加速训练


# def main():
#     """主函数 - 参赛者使用入口"""
#
#     # ========================================================================
#     # 配置区域 - 参赛者修改此处
#     # ========================================================================
#
#     # 方式1: 从命令行参数获取配置文件路径
#     if len(sys.argv) > 1:
#         sumo_cfg = sys.argv[1]
#     else:
#         # 方式2: 直接指定配置文件路径
#         sumo_cfg = r"您的sumo.sumocfg路径"
#
#     # 仿真参数设置
#     MAX_STEPS = 3600 # 最大仿真步数
#     USE_GUI = True  # 是否使用GUI界面
#
#     # ========================================================================
#
#     # 检查配置文件是否存在
#     if not os.path.exists(sumo_cfg):
#         print(f"❌ 配置文件不存在: {sumo_cfg}")
#         print("\n请修改main()函数中的sumo_cfg路径，或使用命令行参数:")
#         print(f"python {sys.argv[0]} <your_config_file.sumocfg>")
#         return
#
#     try:
#         # 创建框架实例
#         framework = SUMOCompetitionFramework(sumo_cfg)
#
#         # 运行仿真
#         framework.run(max_steps=MAX_STEPS, use_gui=USE_GUI)
#
#     except Exception as e:
#         print(f"\n❌ 程序运行失败: {e}")
#         import traceback
#         traceback.print_exc()
#
#
# if __name__ == "__main__":
#     main()