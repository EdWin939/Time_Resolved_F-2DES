import argparse
import numpy as np
import itertools
import os

# ==============================================================================
# MANUAL PARAMETER CONFIGURATION (in ps)
# These values take effect ONLY if command-line arguments are NOT provided.
#
# To FIX a parameter: Just type the number (e.g., 0.59)
# To SWEEP a parameter: Type a tuple (start_val, end_val, num_points)
# ==============================================================================

MANUAL_tauR       = 10000.0          
MANUAL_tauA1_800  = (0.06, 6.0, 2)   
MANUAL_tauA1_850  = 0.59

# Toggle boundaries independently
MANUAL_INCLUDE_LOW = True   # Adds 0.0001
MANUAL_INCLUDE_HIGH = True  # Adds 1000000.0

# ==============================================================================

def get_values(config, add_low, add_high):
    # If it's a fixed number
    if isinstance(config, (int, float)): 
        return [float(config)]
        
    # If it's a sweep tuple like (0.06, 6.0, 7)
    if isinstance(config, (tuple, list)) and len(config) == 3: 
        start, end, num = float(config[0]), float(config[1]), int(config[2])
        mid_points = list(np.geomspace(start, end, num))
        
        result = []
        if add_low:
            result.append(0.0001)
        
        result.extend(mid_points)
        
        if add_high:
            result.append(1000000.0)
            
        return result
        
    # Fallback for explicit lists
    if isinstance(config, list):
        return [float(x) for x in config]
        
    raise ValueError(f"Invalid configuration format: {config}")

def parse_args():
    parser = argparse.ArgumentParser(description="Generate pars.txt for NISE sweep.")
    
    # Helper to parse command line strings into floats or tuples
    def parse_param(arg_string):
        values = arg_string.split(',')
        if len(values) == 1:
            return float(values[0])
        elif len(values) == 3:
            return (float(values[0]), float(values[1]), int(values[2]))
        else:
            raise argparse.ArgumentTypeError(
                "Parameter must be a single float (e.g., 0.59) or "
                "three comma-separated values (start,end,points e.g., 0.06,6.0,7)."
            )

    parser.add_argument('--tauR', type=parse_param, help="Fixed value or sweep (start,end,points)")
    parser.add_argument('--tauA1_800', type=parse_param, help="Fixed value or sweep (start,end,points)")
    parser.add_argument('--tauA1_850', type=parse_param, help="Fixed value or sweep (start,end,points)")
    
    # Flags to disable specific extremes from the command line
    parser.add_argument('--no-low', action='store_true', help="Exclude the 0.0001 boundary")
    parser.add_argument('--no-high', action='store_true', help="Exclude the 1000000.0 boundary")

    return parser.parse_args()

def main():
    args = parse_args()

    # Resolve values: If CLI argument exists, use it. Otherwise, use MANUAL config.
    tauR = args.tauR if args.tauR is not None else MANUAL_tauR
    tauA1_800 = args.tauA1_800 if args.tauA1_800 is not None else MANUAL_tauA1_800
    tauA1_850 = args.tauA1_850 if args.tauA1_850 is not None else MANUAL_tauA1_850
    
    # Resolve extremes: Use manual defaults, but override to False if the CLI flag is passed
    include_low = False if args.no_low else MANUAL_INCLUDE_LOW
    include_high = False if args.no_high else MANUAL_INCLUDE_HIGH

    # Generate combinations
    all_combinations = list(itertools.product(
        get_values(tauR, include_low, include_high),
        get_values(tauA1_800, include_low, include_high),
        get_values(tauA1_850, include_low, include_high)
    ))

    # Ensure output directory exists
    os.makedirs('inputs', exist_ok=True)

    # Save directly to pars.txt with exactly 4 decimal digits
    with open('inputs/pars.txt', 'w') as f:
        for p in all_combinations:
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")

    print("Parameter generation complete!")
    print(f"Total combinations: {len(all_combinations)}")
    print(f"Low extreme (0.0001) included: {include_low}")
    print(f"High extreme (1000000.0) included: {include_high}")

if __name__ == "__main__":
    main()