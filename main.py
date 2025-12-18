import numpy as np
import pickle
import os

# Job roles (actions)
JOB_ROLES = [
    "Software Engineer", "Data Scientist", "Machine Learning Engineer", "AI Engineer",
    "Data Engineer", "Cloud Engineer", "Cybersecurity Engineer", "DevOps Engineer",
    "Embedded Systems Engineer", "Blockchain Developer"
]

# Degrees (0-5)
DEGREES = ["Diploma in Engineering", "Bachelor of Technology (B.Tech / B.E)", "Master of Technology (M.Tech / M.E)",
           "Master of Science (M.Sc)", "PhD", "Other (Engineering-related)"]

# Skills (0-13, binary)
SKILLS = ["Python", "Java", "C / C++", "SQL", "Data Structures & Algorithms", "Machine Learning",
          "Deep Learning", "Reinforcement Learning", "Cloud Computing (AWS / Azure / GCP)",
          "DevOps (Docker, Kubernetes)", "NLP", "Computer Vision", "Cybersecurity", "Blockchain"]

# Experience levels (Deprecated, but kept for compatibility)
EXPERIENCES = ["0 – 1 years", "1 – 3 years", "3 – 5 years", "5+ years"]

class JobRecommendationRL:
    def __init__(self, alpha=0.1, gamma=0.9, epsilon=0.1, q_table_file="q_table.pkl"):
        self.alpha = alpha  # Learning rate
        self.gamma = gamma  # Discount factor
        self.epsilon = epsilon  # Exploration rate
        self.q_table_file = q_table_file
        self.q_table = self.load_q_table()
        self.num_actions = len(JOB_ROLES)

    def load_q_table(self):
        if os.path.exists(self.q_table_file):
            with open(self.q_table_file, 'rb') as f:
                return pickle.load(f)
        return {}  # Empty dict for Q-table

    def save_q_table(self):
        with open(self.q_table_file, 'wb') as f:
            pickle.dump(self.q_table, f)

    def get_state_key(self, degree, job_pref, skills, experience):
        # Encode state as tuple: (degree_idx, job_pref_idx, skills_tuple, exp_idx)
        skills_tuple = tuple(skills)  # Binary list to tuple for hashing
        return (degree, job_pref, skills_tuple, experience)

    def choose_action(self, state_key):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.num_actions)  # Explore
        if state_key in self.q_table:
            return np.argmax(self.q_table[state_key])  # Exploit
        return np.random.randint(self.num_actions)  # Random if unseen

    def update_q_table(self, state_key, action, reward, next_state_key):
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.num_actions)
        if next_state_key not in self.q_table:
            self.q_table[next_state_key] = np.zeros(self.num_actions)
        
        old_value = self.q_table[state_key][action]
        next_max = np.max(self.q_table[next_state_key])
        
        # Q-Learning Update Formula
        new_value = old_value + self.alpha * (reward + self.gamma * next_max - old_value)
        self.q_table[state_key][action] = new_value
        self.save_q_table()  # Persist after update

    def recommend_job(self, degree, job_pref, skills, experience):
        state_key = self.get_state_key(degree, job_pref, skills, experience)
        action = self.choose_action(state_key)
        return JOB_ROLES[action], action

    # --- CRITICAL UPDATE HERE ---
    def provide_feedback(self, degree, job_pref, skills, experience, action, reward):
        """
        Updates the Q-table based on the reward received directly from app.py.
        :param reward: Integer value (+10, 0, or -15)
        """
        state_key = self.get_state_key(degree, job_pref, skills, experience)
        
        # In this simple scenario, the next state is treated as the current state
        # (Bandit-style or single-step RL context)
        next_state_key = state_key 
        
        self.update_q_table(state_key, action, reward, next_state_key)