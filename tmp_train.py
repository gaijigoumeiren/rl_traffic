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
    def __init__(self, sumo_cfg_path):
        # 继承官方初始化逻辑
        self.sumo_cfg_path = sumo_cfg_path
        self.routes_file = None
        self.net_file = None
        self.vehicle_data = []
        self.step_data = []
        self.route_data = {}
        self.vehicle_od_data = {}
        self.cumulative_departed = 0
        self.cumulative_arrived = 0
        self.all_departed_vehicles = set()
        self.all_arrived_vehicles = set()
        self.traffic_lights = ['J5', 'J14', 'J15', 'J17']
        self.available_traffic_lights = []
        self.flow_rate = 0
        self.simulation_time = 0
        self.step_length = 1.0
        self.total_demand = 0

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

    # 官方原有方法：parse_config, parse_routes, initialize_traffic_lights, initialize_environment 保持不变
    # （此处省略，实际使用时需复制官方对应方法）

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
        """训练阶段：DQN控制逻辑"""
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

    # 官方原有方法：get_traffic_light_states, get_vehicle_od, get_route_length, calculate_traveled_distance 保持不变
    # （此处省略，实际使用时需复制官方对应方法）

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
    sumo_cfg = "sumo.sumocfg"  # 替换为实际配置文件路径
    framework = SUMOCompetitionFramework(sumo_cfg)
    framework.run_training(episodes=50, use_gui=False)  # 训练50轮，关闭GUI加速训练