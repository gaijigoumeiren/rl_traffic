"""
# Author: Machenike
# Created on: 2025/12/27
# Enhanced SUMO Competition Framework for Traffic Optimization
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
import itertools


# Enhanced Multi-Agent DQN Model with Graph Neural Network for Traffic Coordination
class TrafficGNN(nn.Module):
    def __init__(self, node_features, edge_features, hidden_dim=64):
        super(TrafficGNN, self).__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(node_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.message_passing = nn.Sequential(
            nn.Linear(2 * hidden_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.output_layer = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, nodes, edges, adj_matrix):
        # Encode nodes and edges
        h_nodes = self.node_encoder(nodes)
        h_edges = self.edge_encoder(edges)
        
        # Message passing
        batch_size, num_nodes, _ = h_nodes.shape
        updated_nodes = h_nodes.clone()
        
        for i in range(num_nodes):
            for j in range(num_nodes):
                if adj_matrix[i, j] > 0:  # If there's an edge
                    msg_input = torch.cat([h_nodes[:, i, :], h_nodes[:, j, :], h_edges], dim=-1)
                    msg = self.message_passing(msg_input)
                    updated_nodes[:, i, :] = updated_nodes[:, i, :] + msg * adj_matrix[i, j]
        
        return self.output_layer(updated_nodes)


class MADDPGActor(nn.Module):
    def __init__(self, state_size, action_size, hidden_dim=64):
        super(MADDPGActor, self).__init__()
        self.gnn = TrafficGNN(node_features=state_size, edge_features=2, hidden_dim=hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.action_out = nn.Linear(hidden_dim, action_size)
        self.tanh = nn.Tanh()

    def forward(self, states, adj_matrix, edges):
        gnn_out = self.gnn(states, edges, adj_matrix)
        x = torch.relu(self.fc1(gnn_out))
        x = torch.relu(self.fc2(x))
        actions = self.tanh(self.action_out(x))  # Output normalized actions
        return actions


class MADDPGCritic(nn.Module):
    def __init__(self, state_size, action_size, n_agents, hidden_dim=64):
        super(MADDPGCritic, self).__init__()
        self.state_size = state_size
        self.action_size = action_size
        self.n_agents = n_agents
        
        # Flatten all states and actions for critic
        total_state_size = state_size * n_agents
        total_action_size = action_size * n_agents
        
        self.fc1 = nn.Linear(total_state_size + total_action_size, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.q_out = nn.Linear(hidden_dim, 1)

    def forward(self, states, actions):
        # Flatten states and actions
        flat_states = states.view(-1, self.state_size * self.n_agents)
        flat_actions = actions.view(-1, self.action_size * self.n_agents)
        
        x = torch.cat([flat_states, flat_actions], dim=1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        q_value = self.q_out(x)
        return q_value


class ReplayBufferMultiAgent:
    def __init__(self, capacity, n_agents):
        self.capacity = capacity
        self.n_agents = n_agents
        self.buffer = deque(maxlen=capacity)

    def add(self, states, actions, rewards, next_states, dones):
        experience = (states, actions, rewards, next_states, dones)
        self.buffer.append(experience)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to tensors
        states = torch.stack([torch.tensor(s, dtype=torch.float32) for s in states])
        actions = torch.stack([torch.tensor(a, dtype=torch.float32) for a in actions])
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
        next_states = torch.stack([torch.tensor(ns, dtype=torch.float32) for ns in next_states])
        dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1)
        
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


class TrafficEnvironment:
    def __init__(self):
        self.cv_type = 'CV'
        self.n_agents = 0  # Will be set dynamically based on number of CVs
        self.state_size = 0  # Will be updated based on enhanced state representation
        self.action_size = 2  # [speed_delta, lane_change]
        self.bottleneck_edges = []  # Will be identified during initialization

    def get_enhanced_state(self, veh_id, all_cv_vehicles):
        """Enhanced state representation for traffic optimization"""
        try:
            # Individual vehicle features
            speed = traci.vehicle.getSpeed(veh_id)
            pos = traci.vehicle.getLanePosition(veh_id)
            edge_id = traci.vehicle.getRoadID(veh_id)
            lane_index = traci.vehicle.getLaneIndex(veh_id)
            
            # Leader and follower info
            leader = traci.vehicle.getLeader(veh_id, 50)
            follower = traci.vehicle.getFollower(veh_id, 50)
            leader_dist = leader[1] if leader else 50.0
            leader_speed = traci.vehicle.getSpeed(leader[0]) if leader else speed
            follower_dist = follower[1] if follower else 50.0
            follower_speed = traci.vehicle.getSpeed(follower[0]) if follower else speed
            
            # Local traffic density
            lane_vehicles = traci.lane.getLastStepVehicleIDs(traci.vehicle.getLaneID(veh_id))
            local_density = len(lane_vehicles) / traci.lane.getLength(traci.vehicle.getLaneID(veh_id))
            
            # Route progress
            route_index = traci.vehicle.getRouteIndex(veh_id)
            route_length = len(traci.vehicle.getRoute(veh_id))
            
            # Bottleneck proximity
            is_approaching_bottleneck = 1.0 if any(bottleneck in edge_id for bottleneck in self.bottleneck_edges) else 0.0
            
            # Construct individual state vector
            individual_state = np.array([
                speed / 30.0,  # Normalize by max speed
                pos / 1000.0,  # Normalize by typical road length
                leader_dist / 50.0,
                follower_dist / 50.0,
                leader_speed / 30.0,
                follower_speed / 30.0,
                lane_index / 5.0,  # Normalize by typical lane count
                local_density,
                route_index / max(route_length, 1),
                is_approaching_bottleneck
            ])
            
            # Get states of all other CV vehicles
            all_states = []
            for other_veh in all_cv_vehicles:
                if other_veh == veh_id:
                    all_states.append(individual_state)
                else:
                    other_state = self.get_basic_state(other_veh)
                    all_states.append(other_state)
            
            return np.stack(all_states)
            
        except Exception as e:
            print(f"Error getting enhanced state for {veh_id}: {e}")
            # Return default state for all agents
            default_state = np.zeros(10)  # 10 features per agent
            return np.stack([default_state for _ in range(len(all_cv_vehicles))])

    def get_basic_state(self, veh_id):
        """Basic state for other vehicles"""
        try:
            speed = traci.vehicle.getSpeed(veh_id)
            pos = traci.vehicle.getLanePosition(veh_id)
            lane_index = traci.vehicle.getLaneIndex(veh_id)
            
            leader = traci.vehicle.getLeader(veh_id, 50)
            leader_dist = leader[1] if leader else 50.0
            leader_speed = traci.vehicle.getSpeed(leader[0]) if leader else speed
            
            return np.array([
                speed / 30.0, pos / 1000.0, leader_dist / 50.0, 
                leader_speed / 30.0, lane_index / 5.0
            ])
        except:
            return np.zeros(5)

    def get_adjacency_matrix(self, cv_vehicles):
        """Create adjacency matrix based on vehicle proximity"""
        n = len(cv_vehicles)
        adj_matrix = np.zeros((n, n))
        
        for i, veh_i in enumerate(cv_vehicles):
            for j, veh_j in enumerate(cv_vehicles):
                if i != j:
                    try:
                        # Calculate distance between vehicles
                        pos_i = traci.vehicle.getPosition(veh_i)
                        pos_j = traci.vehicle.getPosition(veh_j)
                        dist = np.sqrt((pos_i[0] - pos_j[0])**2 + (pos_i[1] - pos_j[1])**2)
                        
                        # Set connection if vehicles are close enough
                        if dist < 100:  # Within 100 meters
                            adj_matrix[i, j] = 1.0
                    except:
                        adj_matrix[i, j] = 0.0
                        
        return adj_matrix

    def calculate_system_reward(self, cv_vehicles, prev_states):
        """System-level reward focusing on efficiency metrics"""
        try:
            # Efficiency-based rewards
            total_speed = 0
            total_progress = 0
            num_vehicles = len(cv_vehicles)
            
            if num_vehicles == 0:
                return 0.0
            
            for veh_id in cv_vehicles:
                try:
                    current_speed = traci.vehicle.getSpeed(veh_id)
                    total_speed += current_speed
                    
                    # Progress towards destination
                    route_index = traci.vehicle.getRouteIndex(veh_id)
                    route_length = len(traci.vehicle.getRoute(veh_id))
                    progress = route_index / max(route_length, 1)
                    total_progress += progress
                    
                except:
                    continue
            
            avg_speed = total_speed / num_vehicles if num_vehicles > 0 else 0
            avg_progress = total_progress / num_vehicles if num_vehicles > 0 else 0
            
            # Efficiency reward (higher average speed is better)
            efficiency_reward = avg_speed / 30.0  # Normalize by max speed
            
            # Progress reward (higher progress is better)
            progress_reward = avg_progress
            
            # Penalty for congestion (low speeds across vehicles)
            congestion_penalty = 0
            if avg_speed < 5:  # If average speed is low, penalize
                congestion_penalty = -0.5
            
            # Penalty for unsafe distances
            unsafe_penalty = 0
            for veh_id in cv_vehicles:
                try:
                    leader = traci.vehicle.getLeader(veh_id, 50)
                    if leader and leader[1] < 10:  # Less than 10m to leader
                        unsafe_penalty -= 0.2
                except:
                    continue
            
            total_reward = efficiency_reward + progress_reward + congestion_penalty + unsafe_penalty
            
            return total_reward / num_vehicles  # Average across all vehicles
            
        except Exception as e:
            print(f"Error calculating system reward: {e}")
            return 0.0


class MADDPGAgent:
    def __init__(self, state_size, action_size, n_agents, lr_actor=1e-4, lr_critic=1e-3):
        self.state_size = state_size
        self.action_size = action_size
        self.n_agents = n_agents
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize actor and critic networks
        self.actor = MADDPGActor(state_size, action_size, hidden_dim=64).to(self.device)
        self.target_actor = MADDPGActor(state_size, action_size, hidden_dim=64).to(self.device)
        self.critic = MADDPGCritic(state_size, action_size, n_agents, hidden_dim=64).to(self.device)
        self.target_critic = MADDPGCritic(state_size, action_size, n_agents, hidden_dim=64).to(self.device)
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        
        # Copy weights to target networks
        self.hard_update(self.target_actor, self.actor)
        self.hard_update(self.target_critic, self.critic)
        
        self.gamma = 0.95
        self.tau = 0.01  # Soft update parameter

    def hard_update(self, target, source):
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(param.data)

    def soft_update(self, target, source):
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - self.tau) + param.data * self.tau)

    def act(self, states, adj_matrix, edges, noise_scale=0.1):
        """Select actions for all agents"""
        states_tensor = torch.FloatTensor(states).unsqueeze(0).to(self.device)
        adj_tensor = torch.FloatTensor(adj_matrix).to(self.device)
        edges_tensor = torch.FloatTensor(edges).to(self.device)
        
        self.actor.eval()
        with torch.no_grad():
            actions = self.actor(states_tensor, adj_tensor, edges_tensor)
        self.actor.train()
        
        # Add noise for exploration
        noise = torch.randn_like(actions) * noise_scale
        actions = actions + noise
        
        # Clamp actions to valid range
        actions = torch.clamp(actions, -1, 1)
        
        return actions.cpu().numpy()[0]

    def learn(self, states, actions, rewards, next_states, dones):
        """Update actor and critic networks"""
        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.FloatTensor(actions).to(self.device)
        rewards_tensor = torch.FloatTensor(rewards).to(self.device)
        next_states_tensor = torch.FloatTensor(next_states).to(self.device)
        dones_tensor = torch.FloatTensor(dones).to(self.device)
        
        # Update critic
        self.critic_optimizer.zero_grad()
        
        next_actions = self.target_actor(next_states_tensor)
        next_q_targets = self.target_critic(next_states_tensor, next_actions.detach())
        q_targets = rewards_tensor + (self.gamma * next_q_targets * (1 - dones_tensor))
        
        q_expected = self.critic(states_tensor, actions_tensor)
        critic_loss = nn.MSELoss()(q_expected, q_targets.detach())
        
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # Update actor
        self.actor_optimizer.zero_grad()
        
        predicted_actions = self.actor(states_tensor)
        actor_loss = -self.critic(states_tensor, predicted_actions).mean()
        
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Soft update target networks
        self.soft_update(self.target_actor, self.actor)
        self.soft_update(self.target_critic, self.critic)


class EnhancedSUMOCompetitionFramework:
    """
    Enhanced SUMO Competition Framework with Multi-Agent Coordination
    """
    def __init__(self, sumo_cfg_path):
        self.sumo_cfg_path = sumo_cfg_path
        self.routes_file = None
        self.net_file = None

        # Data storage
        self.vehicle_data = []
        self.step_data = []
        self.route_data = {}
        self.vehicle_od_data = {}

        # Statistics
        self.cumulative_departed = 0
        self.cumulative_arrived = 0
        self.all_departed_vehicles = set()
        self.all_arrived_vehicles = set()

        # Traffic lights
        self.traffic_lights = ['J5', 'J14', 'J15', 'J17']
        self.available_traffic_lights = []

        # Simulation parameters
        self.flow_rate = 0
        self.simulation_time = 0
        self.step_length = 1.0
        self.total_demand = 0

        # Enhanced training parameters
        self.env = TrafficEnvironment()
        self.cv_type = 'CV'
        self.episode = 0
        self.total_reward = 0
        
        # MADDPG specific parameters
        self.state_size = 10  # Updated based on enhanced state
        self.action_size = 2  # [speed_delta, lane_change]
        self.n_agents = 0  # Will be dynamic
        self.memory = ReplayBufferMultiAgent(capacity=10000, n_agents=10)  # Placeholder
        self.gamma = 0.95
        self.tau = 0.01
        self.batch_size = 32
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        
        # Initialize MADDPG agent (will be reinitialized with correct n_agents)
        self.agent = None

        print("=" * 70)
        print("Enhanced SUMO Competition Framework with Multi-Agent Coordination")
        print("=" * 70)
        print("Framework Structure:")
        print("  Part 1: Environment Initialization")
        print("  Part 2: Enhanced Control Algorithm (MADDPG + GNN)")
        print("  Part 3: Data Collection & Statistics")
        print("=" * 70)

    def parse_config(self):
        """Parse SUMO configuration file"""
        print("\n[Part 1] Initializing Environment...")

        tree = ET.parse(self.sumo_cfg_path)
        root = tree.getroot()

        config_dir = os.path.dirname(self.sumo_cfg_path)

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

        time_step = root.find('.//step-length')
        if time_step is not None:
            self.step_length = float(time_step.get('value', 1.0))

        print(f"✓ Config parsing completed:")
        print(f"  - Network file: {self.net_file}")
        print(f"  - Route file: {self.routes_file}")
        print(f"  - Time step: {self.step_length}s")

    def identify_bottleneck_edges(self):
        """Identify bottleneck edges in the network"""
        try:
            # Look for edges with reduced lanes (typical bottlenecks)
            all_edges = traci.edge.getIDList()
            bottleneck_edges = []
            
            for edge_id in all_edges:
                lanes = traci.edge.getLaneNumber(edge_id)
                # Assuming bottlenecks are edges with fewer lanes than average
                # Or specifically marked edges
                if lanes <= 2:  # Adjust threshold based on scenario
                    bottleneck_edges.append(edge_id)
            
            self.env.bottleneck_edges = bottleneck_edges
            print(f"✓ Identified {len(bottleneck_edges)} potential bottleneck edges")
            
        except Exception as e:
            print(f"Warning: Could not identify bottleneck edges: {e}")
            # Fallback to common patterns
            self.env.bottleneck_edges = []

    def initialize_environment(self, use_gui=True, max_steps=1000):
        """Initialize SUMO simulation environment"""
        print("\n[Part 1] Starting SUMO Simulation...")

        self.parse_config()
        self.identify_bottleneck_edges()

        sumo_binary = "sumo-gui" if use_gui else "sumo"
        sumo_cmd = [
            sumo_binary,
            "-c", self.sumo_cfg_path,
            "--no-warnings", "true",
            "--duration-log.statistics", "true"
        ]

        try:
            traci.start(sumo_cmd)
            print(f"✓ SUMO started successfully (mode: {'GUI' if use_gui else 'CLI'})")
        except Exception as e:
            print(f"❌ SUMO startup failed: {e}")
            return False

        print("✓ Environment initialized!\n")
        return True

    def apply_control_algorithm(self, step):
        """
        Enhanced control algorithm using MADDPG with GNN for multi-agent coordination
        """
        # Get all connected vehicles
        all_vehicles = traci.vehicle.getIDList()
        cv_vehicles = [v for v in all_vehicles if traci.vehicle.getTypeID(v) == self.cv_type]
        
        if not cv_vehicles:
            return  # No CV vehicles to control

        # Update number of agents
        n_agents = len(cv_vehicles)
        if self.agent is None or self.agent.n_agents != n_agents:
            # Reinitialize agent with correct number of agents
            self.agent = MADDPGAgent(
                state_size=self.state_size,
                action_size=self.action_size,
                n_agents=n_agents
            )
            self.n_agents = n_agents
            self.memory = ReplayBufferMultiAgent(capacity=10000, n_agents=n_agents)

        # Store previous states for reward calculation
        prev_states = {}
        for veh_id in cv_vehicles:
            try:
                prev_states[veh_id] = (
                    traci.vehicle.getSpeed(veh_id),
                    traci.vehicle.getLanePosition(veh_id)
                )
            except:
                continue

        # Get enhanced state representation
        states = self.env.get_enhanced_state(cv_vehicles[0], cv_vehicles)  # Get states for all
        adj_matrix = self.env.get_adjacency_matrix(cv_vehicles)
        edges = np.ones((self.state_size, self.action_size))  # Placeholder for edge features

        # Get actions from MADDPG agent
        actions = self.agent.act(states, adj_matrix, edges, noise_scale=self.epsilon)

        # Apply actions to vehicles
        for i, veh_id in enumerate(cv_vehicles):
            if i < len(actions):
                action = actions[i]
                
                # Extract speed and lane change actions
                speed_delta = action[0] * 5.0  # Scale to reasonable speed adjustment
                lane_change_intent = action[1]  # -1 to 1 scale for lane change
                
                # Apply speed control
                current_speed = traci.vehicle.getSpeed(veh_id)
                new_speed = max(0, min(current_speed + speed_delta, traci.vehicle.getMaxSpeed(veh_id)))
                traci.vehicle.setSpeed(veh_id, new_speed)
                
                # Apply lane change based on intent
                if abs(lane_change_intent) > 0.5:  # Significant lane change intent
                    current_lane = traci.vehicle.getLaneIndex(veh_id)
                    target_lane = current_lane
                    if lane_change_intent > 0 and current_lane < traci.lane.getLaneNumber(traci.vehicle.getLaneID(veh_id)) - 1:
                        target_lane = current_lane + 1
                    elif lane_change_intent < 0 and current_lane > 0:
                        target_lane = current_lane - 1
                    
                    if target_lane != current_lane:
                        try:
                            traci.vehicle.changeLane(veh_id, target_lane, 5.0)  # 5 second lane change
                        except:
                            pass  # Lane change failed, continue with current lane

        # Calculate system-level reward
        reward = self.env.calculate_system_reward(cv_vehicles, prev_states)
        self.total_reward += reward

        # Get next states for experience replay
        try:
            next_states = self.env.get_enhanced_state(cv_vehicles[0], cv_vehicles)
            dones = np.zeros((1, 1))  # Episodes don't naturally end in traffic sim
            
            # Store experience
            if len(prev_states) > 0:
                self.memory.add(states, actions, reward, next_states, dones)
        except:
            pass

        # Train agent if we have enough experiences
        if len(self.memory) > self.batch_size:
            experiences = self.memory.sample(self.batch_size)
            states_batch, actions_batch, rewards_batch, next_states_batch, dones_batch = experiences
            self.agent.learn(states_batch, actions_batch, rewards_batch, next_states_batch, dones_batch)

        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def update_target_model(self):
        """同步目标网络"""
        if self.agent is not None:
            # 调用MADDPGAgent中的硬更新方法
            self.agent.hard_update(self.agent.target_actor, self.agent.actor)
            self.agent.hard_update(self.agent.target_critic, self.agent.critic)

    def save_model(self, path="dqn_model.pth"):
        """保存训练好的模型"""
        if self.agent is not None:
            # 保存actor网络
            torch.save({
                'actor_state_dict': self.agent.actor.state_dict(),
                'critic_state_dict': self.agent.critic.state_dict(),
                'target_actor_state_dict': self.agent.target_actor.state_dict(),
                'target_critic_state_dict': self.agent.target_critic.state_dict(),
                'actor_optimizer_state_dict': self.agent.actor_optimizer.state_dict(),
                'critic_optimizer_state_dict': self.agent.critic_optimizer.state_dict(),
            }, path)
            print(f"模型已保存至 {path}")
        else:
            print("警告: 代理尚未初始化，无法保存模型")

    def run_training(self, episodes=100, use_gui=False):
        """Run training episodes"""
        for episode in range(episodes):
            self.episode = episode
            self.total_reward = 0

            # Initialize environment
            if not self.initialize_environment(use_gui=use_gui):
                break

            # Run simulation
            step = 0
            max_steps = 3600  # 1 hour simulation
            while step < max_steps and traci.simulation.getMinExpectedNumber() > 0:
                traci.simulationStep()
                self.apply_control_algorithm(step)
                self.collect_step_data(step)
                step += 1

            print(f"[Training] Episode: {episode}, Total Reward: {self.total_reward:.2f}")
            traci.close()

            # 每10轮保存一次模型
            if episode % 10 == 0:
                self.update_target_model()  # 更新目标网络
                self.save_model(f"dqn_model_ep{episode}.pth")

        # 保存最终模型
        self.update_target_model()
        self.save_model("dqn_model_final.pth")

        # Save results after training
        result = self.save_to_excel(episodes_completed=episodes)
        print(f"\n✅ Training completed! Results saved to: {result['excel_file']}")
        print(f"✅ Final model saved as: dqn_model_final.pth")

    def collect_step_data(self, step):
        """Collect step data"""
        if step % 100 == 0 and step > 0:
            print(f"[Training] Step: {step}, Total Reward: {self.total_reward:.2f}, ε: {self.epsilon:.3f}")

    def save_to_excel(self, output_dir="enhanced_competition_results", episodes_completed=0):
        """Save data to Excel"""
        print(f"\n[Part 3] Saving enhanced simulation data to Excel...")
        # Implementation similar to original but adapted for enhanced framework
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        excel_file = os.path.join(output_dir, f"enhanced_submit_{timestamp}.xlsx")

        # Create summary data
        summary_data = [
            {'Metric': 'Total Reward', 'Value': f"{self.total_reward:.2f}"},
            {'Metric': 'Episodes Completed', 'Value': f"{episodes_completed}"},
            {'Metric': 'Final ε Value', 'Value': f"{self.epsilon:.3f}"},
            {'Metric': 'Simulation Steps', 'Value': f"{len(self.step_data) if hasattr(self, 'step_data') else 0}"}
        ]

        summary_df = pd.DataFrame(summary_data)
        with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
            summary_df.to_excel(writer, sheet_name='Training Summary', index=False)

        print(f"✅ Excel file saved: {excel_file}")
        return {'excel_file': excel_file}


if __name__ == "__main__":
    sumo_cfg = "./sumo.sumocfg"  # Replace with actual config path
    framework = EnhancedSUMOCompetitionFramework(sumo_cfg)
    framework.run_training(episodes=50, use_gui=False)
