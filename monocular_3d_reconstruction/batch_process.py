from app import batch_process_directory

if __name__ == "__main__":
    import sys
    
    input_dir = sys.argv[1] if len(sys.argv) > 1 else "input"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "output"
    
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    
    batch_process_directory(input_dir, output_dir)
