#!/usr/bin/env python3
"""
Debug Dataset Keys
Analyze the actual format of HDF5 dataset keys
"""

import h5py
import ast
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def debug_dataset_keys(dataset_path):
    """Debug the actual format of dataset keys"""
    logger.info(f"Debugging dataset keys from {dataset_path}")
    
    try:
        with h5py.File(dataset_path, 'r') as f:
            all_keys = list(f.keys())
            logger.info(f"Total keys: {len(all_keys)}")
            
            # Analyze first few keys
            print("\n=== FIRST 10 KEYS ===")
            for i, key in enumerate(all_keys[:10]):
                print(f"Key {i}: {key} (type: {type(key)})")
                
                # Try to parse as tuple
                try:
                    if isinstance(key, str):
                        parsed = ast.literal_eval(key)
                        print(f"  Parsed: {parsed} (type: {type(parsed)})")
                        if isinstance(parsed, tuple) and len(parsed) >= 4:
                            print(f"  SNR index: {parsed[3]} (type: {type(parsed[3])})")
                            snr_dB = -20 + (parsed[3] % 20) * 2
                            print(f"  SNR dB: {snr_dB}")
                    else:
                        print(f"  Not a string, cannot parse")
                except Exception as e:
                    print(f"  Parse error: {e}")
                print()
            
            # Check for different key patterns
            print("\n=== KEY PATTERN ANALYSIS ===")
            string_keys = [k for k in all_keys if isinstance(k, str)]
            tuple_keys = [k for k in all_keys if isinstance(k, tuple)]
            other_keys = [k for k in all_keys if not isinstance(k, str) and not isinstance(k, tuple)]
            
            print(f"String keys: {len(string_keys)}")
            print(f"Tuple keys: {len(tuple_keys)}")
            print(f"Other keys: {len(other_keys)}")
            
            if string_keys:
                print(f"\nFirst string key: {string_keys[0]}")
                try:
                    parsed = ast.literal_eval(string_keys[0])
                    print(f"Parsed as: {parsed}")
                except Exception as e:
                    print(f"Parse error: {e}")
            
            if tuple_keys:
                print(f"\nFirst tuple key: {tuple_keys[0]}")
                if len(tuple_keys[0]) >= 4:
                    print(f"SNR index: {tuple_keys[0][3]}")
                    snr_dB = -20 + (tuple_keys[0][3] % 20) * 2
                    print(f"SNR dB: {snr_dB}")
            
    except Exception as e:
        logger.error(f"Error debugging dataset: {e}")
        raise

def main():
    """Main function"""
    dataset_path = "/Users/felixsuarez/Downloads/RadComOta2.45GHz.hdf5"
    debug_dataset_keys(dataset_path)

if __name__ == "__main__":
    main() 