import numpy as np 
from environment import CityGridEnv

env = CityGridEnv(seed=42)

print("initial:")
print("pos:", env.positions) #should be [[4,4], [4,15], [15,10]]
print("grid shape:", env.recorded_map.shape) #should be 20,20
print("num units:", env.n_units) #should be 3 

print("testing unit movement")
new_pos = env.move_unit([4,4], 1)
print(new_pos)#should be moved up by 1 to [3,4]

print("testing grid bounds")
new_pos = env.move_unit([0,4], 1)
print(new_pos)
#shouldn't move because can't go past 0 

print("testing crime generation and detection")
crimes = env.generate_true_crimes() 
print("num generated crimes", len(crimes))
print(crimes[:5])

env.reset()
crime = [(4,4)]
caught, reward = env.evaluate_detection(crime)

print(caught, len(caught))
print(reward)
#should be 1

print("testing take action")
env.reset()
reward = env.take_action([1, 3, 4])
print("reward", reward)
print("true crimes", env.total_true_crimes)
print("caught crimes", env.total_caught_crimes)

print("new pos", env.positions) #should be like [[3, 4], [4, 14], [15, 11]]
