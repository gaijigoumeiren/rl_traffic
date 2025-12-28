# -*- encoding: utf-8 -*-
"""
# Author: Machenike
# Created on: 2025/12/27
# Improved DQN Algorithm for SUMO Competition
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


# Enhanced DQN model with deeper network structure
class EnhancedDQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(EnhancedDQN, self).__init__()
        # Deeper network structure for better feature extraction
        self.fc1 = nn.Linear(state_size, 128)
        self.fc2 = nn.Linear(128, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, action_size)
        # Batch normalization for better training stability
        self.bn1 = nn.BatchNorm1d(128)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(128)
        
    def forward(self, x):
        # Apply batch normalization after activation
        x = torch.relu(self.bn1(self.fc1(x)))
        x = torch.relu(self.bn2(self.fc2(x)))
        x = torch.relu(self.bn3(self.fc3(x)))
        return self.fc4(x)


# Experience replay buffer with prioritized experience replay (simplified version)
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6, beta=0.4):
        self.buffer = deque(maxlen=capacity)
        self.priorities = deque(maxlen=capacity)
        self.alpha = alpha  # Prioritization exponent
        self.beta = beta    # Importance sampling exponent
    
    def add(self, state, action, reward, next_state, done):
        max_priority = max(self.priorities) if self.buffer else 1.0
        self.buffer.append((state, action, reward, next_state, done))
        self.priorities.append(max_priority)
    
    def sample(self, batch_size):
        if len(self.buffer) < batch_size:
            indices = np.arange(len(self.buffer))
        else:
            # Calculate probabilities based on priorities
            priorities = np.array(self.priorities)
            probabilities = priorities ** self.alpha
            probabilities /= probabilities.sum()
            indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
        
        samples = [self.buffer[idx] for idx in indices]
        states, actions, rewards, next_states, dones = zip(*samples)
        
        # Calculate importance weights
        total = len(self.buffer)
        weights = (total * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()
        
        return np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones), indices, np.array(weights)
    
    def update_priorities(self, indices, priorities):
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority
    
    def __len__(self):
        return len(self.buffer)


class SUMOCompetitionFramework:
    """
    Enhanced SUMO Competition Framework with Advanced DQN
    """

    def __init__(self, sumo_cfg_path):
        self.sumo_cfg_path = sumo_cfg_path
        self.routes_file = None
        self.net_file = None

        # Data storage
        self.vehicle_data = []  # Vehicle-level data
        self.step_data = []     # Time step-level data
        self.route_data = {}    # Vehicle route data
        self.vehicle_od_data = {}  # Vehicle OD information

        # Traffic statistics
        self.cumulative_departed = 0  # Cumulative departed vehicles
        self.cumulative_arrived = 0   # Cumulative arrived vehicles
        self.all_departed_vehicles = set()  # All departed vehicles
        self.all_arrived_vehicles = set()    # All arrived vehicles

        # Traffic light monitoring
        self.traffic_lights = ['J5', 'J14', 'J15', 'J17']  # Configurable
        self.available_traffic_lights = []  # Actually available traffic lights

        # Simulation parameters
        self.flow_rate = 0
        self.simulation_time = 0
        self.step_length = 1.0
        self.total_demand = 0  # Theoretical total demand

        # Enhanced DQN parameters
        self.state_size = 20  # Extended state space
        self.action_size = 9  # Action space: speed adjustment (-2, -1, 0, +1, +2) + route adjustment
        self.gamma = 0.99     # Discount factor (increased for long-term planning)
        self.epsilon = 1.0    # Exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.999  # Slower decay for better exploration
        self.learning_rate = 0.0005  # Lower learning rate for stability
        self.batch_size = 64  # Larger batch size
        self.memory = PrioritizedReplayBuffer(20000)  # Larger replay buffer

        # Initialize DQN model with AdamW optimizer for better regularization
        self.model = EnhancedDQN(self.state_size, self.action_size)
        self.target_model = EnhancedDQN(self.state_size, self.action_size)
        self.target_model.load_state_dict(self.model.state_dict())
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        self.criterion = nn.SmoothL1Loss()  # Huber loss for stability

        # Connected vehicle identifier (assuming type is 'CV')
        self.cv_type = 'CV'
        self.episode = 0
        self.total_reward = 0
        
        # Route planning cache
        self.route_cache = {}
        
        print("=" * 70)
        print("Enhanced SUMO Competition Framework with Advanced DQN")
        print("=" * 70)
        print("Framework Structure:")
        print("  1. Environment Initialization (Baseline Environment)")
        print("  2. Advanced Control Algorithm (DQN with Route Planning)")
        print("  3. Data Collection and Statistics")
        print("=" * 70)

    # ========================================================================
    # Part 1: Environment Initialization (Baseline Environment)
    # ========================================================================

    def parse_config(self):
        """Parse SUMO configuration file"""
        print("\n[Part 1] Initializing Baseline Environment...")

        tree = ET.parse(self.sumo_cfg_path)
        root = tree.getroot()

        config_dir = os.path.dirname(self.sumo_cfg_path)

        # Get network and route files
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

        # Get time step
        time_step = root.find('.//step-length')
        if time_step is not None:
            self.step_length = float(time_step.get('value', 1.0))

        print(f"✓ Configuration parsed:")
        print(f"  - Network file: {self.net_file}")
        print(f"  - Route file: {self.routes_file}")
        print(f"  - Time step: {self.step_length}s")

    def parse_routes(self):
        """Parse route file and calculate traffic flow and total demand"""
        if not self.routes_file or not os.path.exists(self.routes_file):
            print("⚠️  Route file does not exist, cannot calculate theoretical demand")
            return

        try:
            tree = ET.parse(self.routes_file)
            root = tree.getroot()

            total_vehs_per_hour = 0
            max_end_time = 0
            total_demand = 0

            # Calculate total demand
            for flow in root.findall('flow'):
                vehs_per_hour = float(flow.get('vehsPerHour', 0))
                begin_time = float(flow.get('begin', 0))
                end_time = float(flow.get('end', 0))

                duration_hours = (end_time - begin_time) / 3600.0
                flow_demand = vehs_per_hour * duration_hours
                total_demand += flow_demand

                total_vehs_per_hour += vehs_per_hour
                max_end_time = max(max_end_time, end_time)

            # Calculate individual trip count
            trip_count = len(root.findall('trip'))
            total_demand += trip_count

            self.simulation_time = max_end_time
            self.flow_rate = total_vehs_per_hour / 3600.0
            self.total_demand = total_demand

            print(f"✓ Traffic demand analysis:")
            print(f"  - Flow rate: {self.flow_rate:.4f} veh/s")
            print(f"  - Simulation duration: {self.simulation_time:.2f} s")
            print(f"  - Theoretical total demand: {self.total_demand:.0f} vehicles")
            print(f"  - Individual trip count: {trip_count}")

        except Exception as e:
            print(f"❌ Failed to parse route file: {e}")

    def initialize_traffic_lights(self):
        """Initialize traffic light monitoring"""
        try:
            all_tls = traci.trafficlight.getIDList()

            for tl_id in self.traffic_lights:
                if tl_id in all_tls:
                    self.available_traffic_lights.append(tl_id)
                else:
                    print(f"⚠️  Traffic light {tl_id} does not exist in the current network")

            print(f"✓ Traffic light monitoring setup:")
            print(f"  - Target traffic lights: {self.traffic_lights}")
            print(f"  - Available traffic lights: {self.available_traffic_lights}")
            print(f"  - All traffic lights: {list(all_tls)}")

        except Exception as e:
            print(f"❌ Failed to initialize traffic lights: {e}")
            self.available_traffic_lights = []

    def initialize_environment(self, use_gui=True, max_steps=1000):
        """Initialize SUMO simulation environment"""
        print("\n[Part 1] Starting SUMO simulation...")

        # Parse configuration
        self.parse_config()
        self.parse_routes()

        # Start SUMO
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
            print(f"❌ Failed to start SUMO: {e}")
            return False

        # Initialize traffic lights
        self.initialize_traffic_lights()

        print("✓ Baseline environment initialization completed!\n")
        return True

    # ========================================================================
    # Part 2: Advanced Control Algorithm Implementation
    # ========================================================================

    def get_edge_congestion(self, edge_id):
        """Get congestion level of an edge"""
        try:
            # Calculate congestion based on vehicle count and edge capacity
            vehicle_count = traci.edge.getLastStepVehicleNumber(edge_id)
            edge_length = traci.edge.getLength(edge_id)
            # Assume 1 vehicle per 10 meters is full capacity
            capacity = edge_length / 10
            congestion = min(vehicle_count / max(capacity, 1), 2.0)  # Cap at 200% congestion
            return congestion
        except:
            return 0.0

    def get_traffic_light_info(self, veh_id):
        """Get traffic light information relevant to the vehicle"""
        try:
            edge_id = traci.vehicle.getRoadID(veh_id)
            # Find the nearest traffic light to this edge
            for tl_id in self.available_traffic_lights:
                controlled_lanes = traci.trafficlight.getControlledLanes(tl_id)
                for lane in controlled_lanes:
                    if lane.startswith(edge_id):
                        # Get detailed traffic light info
                        state = traci.trafficlight.getRedYellowGreenState(tl_id)
                        phase = traci.trafficlight.getPhase(tl_id)
                        next_switch = traci.trafficlight.getNextSwitch(tl_id)
                        current_time = traci.simulation.getTime()
                        remaining_time = max(0, next_switch - current_time)
                        # Normalize state (0=red, 0.5=yellow, 1=green)
                        state_value = 0.0
                        if 'G' in state:
                            state_value = 1.0
                        elif 'Y' in state:
                            state_value = 0.5
                        return state_value, remaining_time / 60.0  # Normalize remaining time
            return 0.5, 0.0  # Default to unknown
        except:
            return 0.5, 0.0

    def get_state(self, veh_id):
        """Extract enhanced state features for a connected vehicle"""
        try:
            # Vehicle's own state
            speed = traci.vehicle.getSpeed(veh_id)
            max_speed = traci.vehicle.getMaxSpeed(veh_id)
            acceleration = traci.vehicle.getAcceleration(veh_id)
            pos = traci.vehicle.getLanePosition(veh_id)
            edge_id = traci.vehicle.getRoadID(veh_id)
            route_index = traci.vehicle.getRouteIndex(veh_id)
            lane_index = traci.vehicle.getLaneIndex(veh_id)
            
            # Get route information
            if veh_id not in self.route_data:
                route_edges = traci.vehicle.getRoute(veh_id)
                route_length = sum(traci.edge.getLength(edge) for edge in route_edges if traci.edge.getLength(edge) > 0)
                self.route_data[veh_id] = {
                    'route_edges': route_edges,
                    'route_length': route_length
                }
            route_info = self.route_data[veh_id]
            route_progress = route_index / max(len(route_info['route_edges']), 1)
            traveled_distance = sum(traci.edge.getLength(edge) for edge in route_info['route_edges'][:route_index] if traci.edge.getLength(edge) > 0) + pos
            remaining_distance = max(route_info['route_length'] - traveled_distance, 0)
            completion_rate = min(traveled_distance / max(route_info['route_length'], 1), 1.0)
            
            # Surrounding vehicles state
            leader = traci.vehicle.getLeader(veh_id, 100)  # 100 meters ahead
            follower = traci.vehicle.getFollower(veh_id, 100)  # 100 meters behind
            
            leader_speed = leader[0] if leader else max_speed
            leader_dist = leader[1] if leader else 100.0
            follower_speed = follower[0] if follower else max_speed
            follower_dist = follower[1] if follower else 100.0
            
            # Traffic light information
            tl_state, tl_remaining = self.get_traffic_light_info(veh_id)
            
            # Edge congestion
            current_edge_congestion = self.get_edge_congestion(edge_id)
            
            # Next edge information
            next_edge_congestion = 0.0
            if route_index < len(route_info['route_edges']) - 1:
                next_edge = route_info['route_edges'][route_index + 1]
                next_edge_congestion = self.get_edge_congestion(next_edge)
            
            # Normalize state features
            state = np.array([
                speed / max_speed,  # Normalized speed
                acceleration / 5.0,  # Normalized acceleration (max 5 m/s²)
                completion_rate,  # Route completion rate (0-1)
                remaining_distance / 1000.0,  # Normalized remaining distance
                leader_speed / max_speed,  # Normalized leader speed
                leader_dist / 100.0,  # Normalized leader distance
                follower_speed / max_speed,  # Normalized follower speed
                follower_dist / 100.0,  # Normalized follower distance
                tl_state,  # Traffic light state (0=red, 0.5=yellow, 1=green)
                tl_remaining,  # Normalized remaining traffic light time
                current_edge_congestion / 2.0,  # Normalized current edge congestion
                next_edge_congestion / 2.0,  # Normalized next edge congestion
                route_progress,  # Normalized route progress
                lane_index / 3.0,  # Normalized lane index (assuming max 3 lanes)
                pos / 1000.0,  # Normalized position on edge
                # Additional features
                traci.vehicle.getCO2Emission(veh_id) / 100.0,  # Normalized CO2 emission
                traci.vehicle.getFuelConsumption(veh_id) / 10.0,  # Normalized fuel consumption
                traci.vehicle.getAccumulatedWaitingTime(veh_id) / 60.0,  # Normalized waiting time
                len(traci.vehicle.getIDList()) / 100.0,  # Normalized total vehicles
                self.flow_rate / 1.0  # Normalized flow rate
            ])
            
            # Ensure state has correct size
            if len(state) < self.state_size:
                state = np.pad(state, (0, self.state_size - len(state)), 'constant')
            elif len(state) > self.state_size:
                state = state[:self.state_size]
                
            return state
        except Exception as e:
            return np.zeros(self.state_size)

    def calculate_reward(self, veh_id, prev_speed, prev_completion):
        """Calculate multi-objective reward"""
        try:
            current_speed = traci.vehicle.getSpeed(veh_id)
            max_speed = traci.vehicle.getMaxSpeed(veh_id)
            acceleration = traci.vehicle.getAcceleration(veh_id)
            
            # Get current route info
            route_info = self.route_data.get(veh_id, {'route_edges': [], 'route_length': 1})
            route_index = traci.vehicle.getRouteIndex(veh_id)
            pos = traci.vehicle.getLanePosition(veh_id)
            
            # Calculate current completion rate
            traveled_distance = sum(traci.edge.getLength(edge) for edge in route_info['route_edges'][:route_index] if traci.edge.getLength(edge) > 0) + pos
            completion_rate = min(traveled_distance / max(route_info['route_length'], 1), 1.0)
            
            # 1. Efficiency reward (speed and progress)
            speed_efficiency = current_speed / max_speed
            progress_reward = (completion_rate - prev_completion) * 100  # Large reward for progress
            
            # 2. Safety reward (avoid collisions and sudden changes)
            leader = traci.vehicle.getLeader(veh_id, 15)  # 15 meters safety distance
            follower = traci.vehicle.getFollower(veh_id, 15)
            collision_penalty = -50 if (leader or follower) else 0
            
            # Smooth driving reward (avoid sudden acceleration)
            smoothness_reward = -abs(acceleration) * 2
            
            # 3. Traffic light reward (obey traffic rules)
            tl_state, _ = self.get_traffic_light_info(veh_id)
            traffic_light_reward = -20 if (current_speed > 0 and tl_state == 0) else 0
            
            # 4. Environmental reward (fuel efficiency)
            fuel_consumption = traci.vehicle.getFuelConsumption(veh_id) / 10.0  # Normalize
            eco_reward = -fuel_consumption
            
            # 5. Arrival reward (bonus for reaching destination)
            arrival_reward = 100 if completion_rate >= 0.99 else 0
            
            # Combine all rewards with appropriate weights
            total_reward = (
                speed_efficiency * 5 +
                progress_reward +
                collision_penalty +
                smoothness_reward +
                traffic_light_reward +
                eco_reward +
                arrival_reward
            )
            
            return total_reward, completion_rate
        except Exception as e:
            return -10, prev_completion

    def select_action(self, state):
        """Select action based on ε-greedy policy"""
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)  # Exploration: random action
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state_tensor)
        return torch.argmax(q_values).item()  # Exploitation: best action

    def get_alternative_routes(self, veh_id):
        """Get alternative routes for the vehicle"""
        try:
            current_route = traci.vehicle.getRoute(veh_id)
            origin = current_route[0]
            destination = current_route[-1]
            
            # Check cache first
            cache_key = (origin, destination)
            if cache_key in self.route_cache:
                return self.route_cache[cache_key]
            
            # Request alternative routes from SUMO
            # Note: This requires SUMO to be built with route replacement enabled
            try:
                # Get 2 alternative routes
                routes = traci.simulation.findRoute(origin, destination)
                if routes is not None and routes.edges:
                    alternative_route = list(routes.edges)
                    self.route_cache[cache_key] = [current_route, alternative_route]
                    return [current_route, alternative_route]
            except:
                # Fallback to current route if route replacement fails
                return [current_route]
        except:
            return []

    def execute_action(self, veh_id, action_idx, prev_speed):
        """Execute action (speed adjustment and route planning)"""
        try:
            current_speed = traci.vehicle.getSpeed(veh_id)
            max_speed = traci.vehicle.getMaxSpeed(veh_id)
            
            # Action mapping: 0-4 for speed adjustment, 5-8 for route adjustment
            speed_action = action_idx % 5  # Speed adjustment part
            route_action = action_idx // 5  # Route adjustment part
            
            # Execute speed adjustment
            speed_delta = (speed_action - 2)  # Maps to -2, -1, 0, +1, +2 m/s
            new_speed = max(0, min(current_speed + speed_delta, max_speed))
            traci.vehicle.setSpeed(veh_id, new_speed)
            
            # Execute route adjustment (only if needed)
            if route_action > 0:
                alternative_routes = self.get_alternative_routes(veh_id)
                if len(alternative_routes) > route_action:
                    new_route = alternative_routes[route_action]
                    traci.vehicle.setRoute(veh_id, new_route)
                    # Update route data
                    route_length = sum(traci.edge.getLength(edge) for edge in new_route if traci.edge.getLength(edge) > 0)
                    self.route_data[veh_id] = {
                        'route_edges': new_route,
                        'route_length': route_length
                    }
            
            return new_speed
        except:
            return prev_speed

    def replay(self):
        """Experience replay with prioritized experience replay"""
        if len(self.memory) < self.batch_size:
            return
            
        # Sample from memory
        states, actions, rewards, next_states, dones, indices, weights = self.memory.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)
        weights = torch.FloatTensor(weights)
        
        # Get current Q values
        current_q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Get next Q values from target model
        with torch.no_grad():
            next_q = self.target_model(next_states).max(1)[0]
            target_q = rewards + (self.gamma * next_q * (1 - dones))
        
        # Calculate loss with importance weights
        loss = self.criterion(current_q, target_q)
        weighted_loss = (loss * weights).mean()
        
        # Update model
        self.optimizer.zero_grad()
        weighted_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)  # Gradient clipping
        self.optimizer.step()
        
        # Update priorities
        td_errors = torch.abs(current_q - target_q).detach().numpy()
        self.memory.update_priorities(indices, td_errors + 1e-6)  # Add small epsilon to avoid zero priorities

    def apply_control_algorithm(self, step):
        """Apply enhanced control algorithm with DQN"""
        # Get all connected vehicles (type CV)
        all_vehicles = traci.vehicle.getIDList()
        cv_vehicles = [v for v in all_vehicles if traci.vehicle.getTypeID(v) == self.cv_type]
        
        for veh_id in cv_vehicles:
            try:
                # Get initial completion rate for reward calculation
                if veh_id in self.route_data:
                    route_info = self.route_data[veh_id]
                    route_index = traci.vehicle.getRouteIndex(veh_id)
                    pos = traci.vehicle.getLanePosition(veh_id)
                    traveled_distance = sum(traci.edge.getLength(edge) for edge in route_info['route_edges'][:route_index] if traci.edge.getLength(edge) > 0) + pos
                    prev_completion = min(traveled_distance / max(route_info['route_length'], 1), 1.0)
                else:
                    prev_completion = 0.0
                
                # Extract state
                state = self.get_state(veh_id)
                
                # Select action
                action_idx = self.select_action(state)
                
                # Execute action (speed and route adjustment)
                prev_speed = traci.vehicle.getSpeed(veh_id)
                new_speed = self.execute_action(veh_id, action_idx, prev_speed)
                
                # Calculate reward
                reward, current_completion = self.calculate_reward(veh_id, prev_speed, prev_completion)
                self.total_reward += reward
                
                # Extract next state
                next_state = self.get_state(veh_id)
                done = False  # Single step doesn't end, continue training
                
                # Store experience
                self.memory.add(state, action_idx, reward, next_state, done)
                
            except Exception as e:
                continue
        
        # Experience replay update
        self.replay()
        
        # Decay exploration rate
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    # ========================================================================
    # Part 3: Data Collection and Statistics (Keep original functionality)
    # ========================================================================

    def get_traffic_light_states(self):
        """Get traffic light states"""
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
        """Get vehicle OD information"""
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
        """Calculate total route length"""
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
        """Calculate distance traveled by vehicle"""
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
        """Collect data for each time step"""
        current_time = step * self.step_length

        # Get current active vehicles
        current_vehicle_ids = set(traci.vehicle.getIDList())

        # Update cumulative statistics
        current_arrived_ids = set(traci.simulation.getArrivedIDList())
        current_departed_ids = set(traci.simulation.getDepartedIDList())

        new_arrivals = current_arrived_ids - self.all_arrived_vehicles
        self.all_arrived_vehicles.update(new_arrivals)
        self.cumulative_arrived = len(self.all_arrived_vehicles)

        new_departures = current_departed_ids - self.all_departed_vehicles
        self.all_departed_vehicles.update(new_departures)
        self.cumulative_departed = len(self.all_departed_vehicles)

        # Get traffic light states
        traffic_light_states = self.get_traffic_light_states()

        # Record time step-level data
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

        # Collect vehicle-level data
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

        # Progress report
        if step % 100 == 0:
            print(f"[Step {step}] Active: {len(current_vehicle_ids)}, "
                  f"Arrived: {self.cumulative_arrived}, "
                  f"Departed: {self.cumulative_departed}, "
                  f"Total Reward: {self.total_reward:.2f}")

    def save_to_excel(self, output_dir="competition_results"):
        """Save data to Excel file"""
        print(f"\n[Part 3] Saving simulation data to Excel...")

        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Generate Excel filename
        excel_file = os.path.join(output_dir, f"submit_{timestamp}.xlsx")

        # Prepare simulation parameters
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
            'collection_timestamp': timestamp,
            'episode': self.episode,
            'final_reward': self.total_reward
        }

        # Create Excel writer
        with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:

            # 1. Write summary sheet
            print(f"✓ Creating summary...")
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
                {'指标': '训练轮次', '数值': params['episode']},
                {'指标': '最终奖励', '数值': f"{params['final_reward']:.2f}"},
                {'指标': '数据收集时间', '数值': timestamp}
            ]

            summary_df = pd.DataFrame(summary_data)
            summary_df.to_excel(writer, sheet_name='数据汇总', index=False)

            # Format summary sheet
            worksheet = writer.sheets['数据汇总']
            worksheet.column_dimensions['A'].width = 25
            worksheet.column_dimensions['B'].width = 40

            for cell in worksheet[1]:
                cell.font = Font(bold=True, size=11, color="FFFFFF")
                cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                cell.alignment = Alignment(horizontal='center', vertical='center')

            # 2. Write simulation parameters sheet
            print(f"✓ Writing simulation parameters...")
            params_data = []
            for key, value in params.items():
                if isinstance(value, list):
                    value = ', '.join(map(str, value))
                params_data.append({'参数名称': key, '参数值': str(value)})

            params_df = pd.DataFrame(params_data)
            params_df.to_excel(writer, sheet_name='仿真参数', index=False)

            # Format parameters sheet
            worksheet = writer.sheets['仿真参数']
            worksheet.column_dimensions['A'].width = 30
            worksheet.column_dimensions['B'].width = 50

            for cell in worksheet[1]:
                cell.font = Font(bold=True, size=11, color="FFFFFF")
                cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                cell.alignment = Alignment(horizontal='center', vertical='center')

            # 3. Write time step data sheet
            if self.step_data:
                print(f"✓ Writing time step data...")
                step_df = pd.DataFrame(self.step_data)
                step_df.to_excel(writer, sheet_name='时间步数据', index=False)

                # Format
                worksheet = writer.sheets['时间步数据']
                for cell in worksheet[1]:
                    cell.font = Font(bold=True, size=11, color="FFFFFF")
                    cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                    cell.alignment = Alignment(horizontal='center', vertical='center')

                print(f"  - Records: {len(step_df):,}")

                tl_columns = [col for col in step_df.columns if
                              any(tl_id in col for tl_id in self.available_traffic_lights)]
                if tl_columns:
                    print(f"  - Traffic light data columns: {len(tl_columns)}")

            # 4. Write vehicle data sheet
            if self.vehicle_data:
                print(f"✓ Writing vehicle data...")
                vehicle_df = pd.DataFrame(self.vehicle_data)
                vehicle_df.to_excel(writer, sheet_name='车辆数据', index=False)

                # Format
                worksheet = writer.sheets['车辆数据']
                for cell in worksheet[1]:
                    cell.font = Font(bold=True, size=11, color="FFFFFF")
                    cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                    cell.alignment = Alignment(horizontal='center', vertical='center')

                print(f"  - Records: {len(vehicle_df):,}")
                print(f"  - Unique vehicles: {vehicle_df['vehicle_id'].nunique()}")

                if 'origin' in vehicle_df.columns:
                    unique_od_pairs = vehicle_df.groupby('vehicle_id')[['origin', 'destination']].first()
                    print(f"  - Unique OD pairs: {len(unique_od_pairs.drop_duplicates())}")

        # Data statistics report
        print(f"\n{'=' * 70}")
        print(f"Data Collection Statistics Report")
        print(f"{'=' * 70}")
        print(f"Theoretical total demand:     {self.total_demand:.0f} vehicles")
        print(f"Actual cumulative departed:   {self.cumulative_departed} vehicles")
        print(f"Actual cumulative arrived:    {self.cumulative_arrived} vehicles")
        print(f"Training episode:             {self.episode}")
        print(f"Final total reward:           {self.total_reward:.2f}")
        print(f"{'=' * 70}")
        print(f"\n✅ Excel file saved: {excel_file}")
        print(f"\nExcel contains the following sheets:")
        print(f"  1. 数据汇总 - Key indicator statistics")
        print(f"  2. 仿真参数 - Complete simulation configuration")
        print(f"  3. 时间步数据 - System state at each time step")
        print(f"  4. 车辆数据 - Detailed data for each vehicle at each step")

        return {'excel_file': excel_file}

    def run(self, max_steps=3600, use_gui=True):
        """Run complete simulation process"""
        print("\nStarting SUMO competition simulation framework...")
        print(f"Maximum steps: {max_steps}\n")

        # Part 1: Initialize Baseline environment
        if not self.initialize_environment(use_gui=use_gui, max_steps=max_steps):
            print("❌ Environment initialization failed")
            return False

        # Simulation main loop
        print(f"\n{'=' * 70}")
        print("[Part 2] Running control algorithm...")
        print(f"{'=' * 70}\n")

        step = 0
        try:
            while step < max_steps:
                # Execute simulation step
                traci.simulationStep()

                # Part 2: Apply control algorithm
                self.apply_control_algorithm(step)

                # Part 3: Collect data
                self.collect_step_data(step)

                step += 1

                # Check if simulation should end
                if traci.simulation.getMinExpectedNumber() <= 0 and step > 100:
                    print(f"\nSimulation naturally ended at step {step}")
                    break

        except Exception as e:
            print(f"\n❌ Error during simulation: {e}")
            import traceback
            traceback.print_exc()

        finally:
            traci.close()

        # Part 3: Save data to Excel
        print(f"\n{'=' * 70}")
        result = self.save_to_excel()

        print(f"\n✅ Simulation completed!")
        print(f"\nExcel file for evaluation: {result['excel_file']}")

        return True

    def run_training(self, episodes=100, use_gui=False):
        """Run multiple training episodes"""
        for episode in range(episodes):
            self.episode = episode
            self.total_reward = 0
            self.epsilon = max(self.epsilon_min, self.epsilon * 0.95)  # Decay per episode
            
            # Reset data storage for each episode
            self.vehicle_data = []
            self.step_data = []
            self.route_data = {}
            self.vehicle_od_data = {}
            self.cumulative_departed = 0
            self.cumulative_arrived = 0
            self.all_departed_vehicles = set()
            self.all_arrived_vehicles = set()

            print(f"\n{'=' * 70}")
            print(f"Starting Training Episode {episode+1}/{episodes}")
            print(f"{'=' * 70}")
            print(f"Initial epsilon: {self.epsilon:.3f}")

            # Initialize simulation
            if not self.initialize_environment(use_gui=use_gui):
                break

            # Run simulation
            step = 0
            max_steps = int(self.simulation_time / self.step_length) + 2000
            while step < max_steps and traci.simulation.getMinExpectedNumber() > 0:
                traci.simulationStep()
                self.apply_control_algorithm(step)
                self.collect_step_data(step)
                step += 1

            # Update target network periodically
            if episode % 5 == 0:
                self.target_model.load_state_dict(self.model.state_dict())
                print(f"Target network updated at episode {episode}")

            # Save model periodically
            if episode % 10 == 0:
                model_path = f"dqn_model_ep{episode}.pth"
                torch.save({
                    'episode': episode,
                    'model_state_dict': self.model.state_dict(),
                    'target_model_state_dict': self.target_model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'epsilon': self.epsilon,
                    'total_reward': self.total_reward
                }, model_path)
                print(f"Model saved to {model_path}")

            # Save data
            self.save_to_excel(output_dir=f"training_results/episode_{episode}")

            print(f"\n{'=' * 70}")
            print(f"Training Episode {episode+1} Completed")
            print(f"{'=' * 70}")
            print(f"Total steps: {step}")
            print(f"Total reward: {self.total_reward:.2f}")
            print(f"Final epsilon: {self.epsilon:.3f}")
            print(f"Arrived vehicles: {self.cumulative_arrived}")
            print(f"Departed vehicles: {self.cumulative_departed}")
            print(f"{'=' * 70}")

            traci.close()


if __name__ == "__main__":
    sumo_cfg = "D:\\PyWorkSpace\\仿真环境-初赛\\sumo.sumocfg"  # Update with your actual path
    framework = SUMOCompetitionFramework(sumo_cfg)
    framework.run_training(episodes=50, use_gui=False)  # Train for 50 episodes, no GUI
