import time
import os
import serial

# Note: You will need the lynxmotion_lss package installed: pip install lynxmotion_lss
import csv
import sys
import lss
import lss_const

# 1. Configuration Setup
CABLE_PORT = "/dev/ttyUSB0" # Change to "COM3", "COM4", etc., if you are on Windows
BAUD_RATE = lss_const.LSS_DefaultBaud # Default LSS baud rate
data_log_path = "robot_positions.txt"
#CST_LSS_Baud = lss.LSS_DefaultBaud

#lss.initBus(CABLE_PORT, CST_LSS_Baud)

# Define your 5 servo IDs (e.g., Base, Shoulder, Elbow, Wrist, Gripper)
servo_ids = [1, 2, 3, 4, 5]

# 2. Initialize the LSS Bus Connection
try:
	lss.initBus(CABLE_PORT, BAUD_RATE)
	print(f"Connected to robot on port {CABLE_PORT} successfully.")
except Exception as e:
	print(f"Error connecting to the robot: {e}")
	print("Make sure your USB cable is plugged in and the port matches your OS.")
	exit()

# 3. Configure Servos for "Manual Move" (Limp Mode)
print("\nSetting all servos to Limp Mode so you can move the robot freely by hand...")
for s_id in servo_ids:
# Sending 'limp' or zero stiffness commands lets you manually pose the arm
	lss.sendCommand(s_id, lss.LSS_ActionLimparm)

print("Ready! Move the robot around. Recording coordinates every 0.1 seconds.")
print("Press Ctrl+C to stop recording and save the file.\n")

# Open the file to record your data
with open(data_log_path, "w", encoding="utf-8") as f:
# Write a header line so you know which column is which servo
	f.write("servo1,servo2,servo3,servo4,servo5\n")

	try:
		while True:
			current_positions = []

# Query each of the 5 servos for its current query position (in tenths of a degree)
			for s_id in servo_ids:
				pos = lss.sendCommand(s_id, lss.LSS_QueryPosition)

# Fallback if a servo fails to reply in time
				if pos is None:
					pos = 0

				current_positions.append(str(pos))

# Join the 5 numbers together with commas (e.g., "120,45,-10,90,0")
			line_of_data = ",".join(current_positions)

# Print to the terminal so you can see it working live
			print(f"Recorded Step: {line_of_data}")

# Save it to the text file
			f.write(line_of_data + "\n")

# Pause for a split second before gathering the next position snapshot
			time.sleep(0.1)

	except KeyboardInterrupt:
		print(f"\nRecording stopped! All data safely saved to '{data_log_path}'.")
		print("You can now pass this dataset into your files.")
