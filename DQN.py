import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np
import copy
class DQN:
    def __init__(self,model,gamma=0.9,learnging_rate=0.0001, tau = None, device = None):
        self.model = model
        self.act_dim = model.act_dim
        self.act_model = model.act_branch
        self.move_model = model.move_branch
        self.gamma = gamma
        self.lr = learnging_rate
        self.tau = tau
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # --------------------------训练模型--------------------------- # 
        self.act_model.optimizer = optim.Adam(params=self.act_model.parameters(), lr = self.lr)
        self.act_model.loss_func = nn.MSELoss()

        self.move_model.optimizer = optim.Adam(params=self.move_model.parameters(), lr = self.lr)
        self.move_model.loss_func = nn.MSELoss()
        # self.act_model.train_loss = tf.metrics.Mean(name="train_loss")
        # ------------------------------------------------------------ #
        self.act_global_step = 0
        self.move_global_step = 0
        self.update_target_steps = 100  # 每隔200个training steps再把model的参数复制到target_model中

        self.act_target_model = copy.deepcopy(self.act_model).to(self.device).eval()
        self.move_target_model = copy.deepcopy(self.move_model).to(self.device).eval()
        for p in self.act_target_model.parameters():
            p.requires_grad = False

        self.epochs_per_train = 1

        self.act_global_step = 0
        self.move_global_step = 0
        self.update_target_steps = 100

        # 记录
        self.model.act_loss = []
        self.model.move_loss = []

    # train functions for act model
    @torch.no_grad()
    def act_predict(self, obs: torch.Tensor) -> torch.Tensor:
        self.act_model.eval()
        return self.act_model(obs)

    def act_train_step(self, action: torch.tensor, features: torch.Tensor, labels: torch.Tensor):
        """ 训练步骤
        """
        self.act_model.train()
        q_all = self.act_model(features)
        batch_idx = torch.arange(q_all.size(0), device = q_all.device)
        q_sa = q_all[batch_idx, action]
        loss = self.act_model.loss_func(q_sa, labels)
        self.act_model.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.act_model.parameters(), max_norm=10)
        self.act_model.optimizer.step()
        return loss

        # self.act_model.train_loss.update_state(loss)
    def act_train_model(self,action,features,labels,epochs=1):
        """ 训练模型
        """
        last_loss = None
        for _ in range(epochs):
            last_loss = self.act_train_step(action,features,labels)
        return last_loss
    
    @torch.no_grad()
    def _act_compute_target_q(self, reward: torch.Tensor, next_obs: torch.Tensor, done: torch.Tensor)->torch.Tensor:
        next_q = self.act_model(next_obs)
        max_next_q, _ = torch.max(next_q, dim=1)
        target_q = reward + (1 - done) * self.gamma * max_next_q
        return target_q

    def act_learn(self,obs,action,reward,next_obs,done):
        """ 使用DQN算法更新self.act_model的value网络
        """
        with torch.no_grad():
            target_q = self._compute_target_q(reward=reward, next_obs=next_obs, done=done)
        loss = self.act_train_model(action=action, features=obs, labels=target_q, epochs = self.epochs_per_train)
        self.act_global_step += 1

        if self.tau is not None:
            self.soft_updata(self.act_target_model, self.act_model)
        elif self.act_global_step % self.update_target_steps == 0:
            self.hard_updata(self.act_target_model, self.act_model)
        return loss
    

    def move_predict(self, obs):
        with torch.no_grad():
            self.move_model.eval()
            return self.move_model(obs)

    def move_train_step(self,action,features,labels):
        """ 训练步骤
        """
        self.move_model.train()
        q_all = self.move_model(features)
        batch_idx = torch.arange(q_all.size(0), device=self.device)
        q_sa = q_all[batch_idx, action]
        loss = self.move_model.loss_func(q_sa, labels)
        self.move_model.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.move_model.parameters(), max_norm=10)
        self.move_model.optimizer.step()
        return loss
    def move_train_model(self,action,features,labels,epochs=1):
        """ 训练模型
        """
        for _ in range(epochs):
            last_loss = self.move_train_step(action = action, features = features, labels = labels)
            return last_loss

    def _move_compute_target_q(self, reward, next_obs, done):
        next_q = self.move_target_model(next_obs)
        max_next_q , _ = torch.max(next_q, dim = 1)
        target_q = reward + (1 - done) * self.gamma * max_next_q
        return target_q

        return None
    def move_learn(self,obs,action,reward,next_obs,terminal):
        
        with torch.no_grad():
            label = self._move_compute_target_q(reward = reward, next_obs = next_obs, done = terminal)
        loss = self.move_train_model(action = action, features = obs, labels = label, epochs = self.epochs_per_train)
        self.move_global_step += 1

        if self.tau is not None:
            self._soft_update(self.move_target_model, self.move_model)
        elif self.move_global_step % self.update_target_steps == 0:
            self._hard_update(target = self.move_target_model, source = self.move_model)
        return loss

    @torch.no_grad()
    def _hard_update(self, target: nn.Module, source: nn.Module) -> None:
        target.load_state_dict(source.state_dict())

    @torch.no_grad()
    def _soft_update(self, target: nn.Module, source: nn.Module) -> None:
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.lerp_(source_param.data, self.tau) 
