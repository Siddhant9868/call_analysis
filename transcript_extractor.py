#!/usr/bin/env python3
"""
Transcript Extractor for Yulu Analysis Pipeline

This script extracts transcripts from the output/blr folder JSON files
and provides them as demo transcripts with control over the first n transcripts.
"""

import json
import os
import glob
from pathlib import Path
from typing import List, Tuple, Optional


def extract_transcript_from_json(json_file_path: str) -> Optional[str]:
    """
    Extract the transcript text from a JSON file.
    
    Args:
        json_file_path: Path to the JSON file
        
    Returns:
        Transcript text if successful, None otherwise
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        # Extract transcript from the JSON structure
        if 'transcript' in data:
            return data['transcript']
        else:
            print(f"Warning: No transcript found in {json_file_path}")
            return None
            
    except Exception as e:
        print(f"Error reading {json_file_path}: {e}")
        return None


def get_transcript_files(source_folder: str = "output/blr") -> List[str]:
    """
    Get all JSON transcript files from the blr folder.
    
    Args:
        source_folder: Path to the blr folder containing JSON files
        
    Returns:
        List of JSON file paths sorted by filename
    """
    if not os.path.exists(source_folder):
        print(f"Error: Folder {source_folder} does not exist")
        return []
    
    # Get all JSON files and sort them by filename
    json_files = glob.glob(os.path.join(source_folder, "*.json"))
    json_files.sort(key=lambda x: os.path.basename(x))
    
    return json_files


def extract_demo_transcripts(source_folder: str = "output/blr", 
                           max_transcripts: Optional[int] = None) -> List[Tuple[str, str]]:
    """
    Extract demo transcripts from the blr folder.
    
    Args:
        source_folder: Path to the blr folder containing JSON files
        max_transcripts: Maximum number of transcripts to extract (None for all)
        
    Returns:
        List of tuples (transcript_id, transcript_text)
    """
    json_files = get_transcript_files(source_folder)
    
    if not json_files:
        print("No JSON files found in the blr folder")
        return []
    
    # Limit the number of transcripts if specified
    if max_transcripts is not None:
        json_files = json_files[:max_transcripts]
    
    transcripts = []
    
    for json_file in json_files:
        transcript_id = os.path.basename(json_file).replace('.json', '')
        transcript_text = extract_transcript_from_json(json_file)
        
        if transcript_text:
            transcripts.append((transcript_id, transcript_text))
            print(f"Extracted transcript: {transcript_id}")
        else:
            print(f"Failed to extract transcript: {transcript_id}")
    
    print(f"\nSuccessfully extracted {len(transcripts)} transcripts")
    return transcripts


def update_transcripts_file(transcripts: List[Tuple[str, str]], 
                          output_file: str = "analysis/transcripts.py"):
    """
    Update the transcripts.py file with the extracted transcripts.
    
    Args:
        transcripts: List of (transcript_id, transcript_text) tuples
        output_file: Path to the output transcripts.py file
    """
    if not transcripts:
        print("No transcripts to write")
        return
    
    # Create the content for the transcripts.py file
    content = """# -----------------------------
# EXTRACTED TRANSCRIPTS from output/blr folder
# -----------------------------
"""
    
    # Add each transcript as a variable
    for i, (transcript_id, transcript_text) in enumerate(transcripts):
        var_name = f"T{i+1}"
        content += f'{var_name} = """{transcript_text}"""\n\n'
    
    # Create the DEMO_TRANSCRIPTS list
    content += "DEMO_TRANSCRIPTS = [\n"
    for i, (transcript_id, transcript_text) in enumerate(transcripts):
        var_name = f"T{i+1}"
        content += f'    ("{transcript_id}", {var_name}),\n'
    content += "]\n"
    
    # Write to file
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"Successfully updated {output_file}")
    except Exception as e:
        print(f"Error writing to {output_file}: {e}")


def main():
    """Main function to run the transcript extraction."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract transcripts from output/blr folder")
    parser.add_argument("--max", "-n", type=int, default=None,
                       help="Maximum number of transcripts to extract (default: all)")
    parser.add_argument("--output", "-o", default="analysis/transcripts.py",
                       help="Output file path (default: analysis/transcripts.py)")
    parser.add_argument("--source-folder", default="output/blr",
                       help="Path to source folder (default: output/blr)")
    
    args = parser.parse_args()
    
    print(f"Extracting transcripts from {args.source_folder}")
    if args.max:
        print(f"Limiting to first {args.max} transcripts")
    
    # Extract transcripts
    transcripts = extract_demo_transcripts(args.source_folder, args.max)
    
    if transcripts:
        # Update the transcripts.py file
        update_transcripts_file(transcripts, args.output)
        
        # Print summary
        print(f"\nSummary:")
        print(f"- Total transcripts extracted: {len(transcripts)}")
        print(f"- Output file: {args.output}")
        print(f"- Transcript IDs: {[tid for tid, _ in transcripts]}")
    else:
        print("No transcripts were extracted")


if __name__ == "__main__":
    main() 