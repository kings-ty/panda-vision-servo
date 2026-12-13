#!/usr/bin/env python3

import subprocess
import time
import os

def main():
    print("🚀 Starting Simple Panda ROS2 Demo")
    print("=" * 50)
    
    # Change to the script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    try:
        # Start MuJoCo node in background
        print("🤖 Starting MuJoCo simulator...")
        mujoco_process = subprocess.Popen(
            ['python3', 'mujoco_node.py'], 
            stdout=subprocess.PIPE, 
            stderr=subprocess.STDOUT
        )
        
        time.sleep(3)  # Wait for MuJoCo to initialize
        
        # Start demo controller
        print("🎭 Starting demo controller...")
        demo_process = subprocess.Popen(
            ['python3', 'demo_node.py'],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT
        )
        
        print("✅ Both nodes started!")
        print("📺 Check MuJoCo viewer window")
        print("🛑 Press Ctrl+C to stop")
        
        # Wait for processes
        mujoco_process.wait()
        demo_process.wait()
        
    except KeyboardInterrupt:
        print("\n🛑 Stopping demo...")
        try:
            mujoco_process.terminate()
            demo_process.terminate()
        except:
            pass
        print("✅ Demo stopped")

if __name__ == '__main__':
    main()