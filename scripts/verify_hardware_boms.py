#!/usr/bin/env python3
"""
Hardware Manufacturing BOM Verification Suite
Stratum Research Group — Quality & Physical Coherence Audit
"""

import json
import os
import sys

def verify_boms():
    bom_files = [
        "build/engineering_specs/volume_v_equipment_bom.json",
        "build/engineering_specs/advanced_products_bom.json",
        "build/engineering_specs/tomes_hardware_bom.json"
    ]
    
    total_subsystems = 0
    total_parts = 0
    
    print("=== Validating Stratum Hardware Manufacturing BOMs ===")
    
    for filepath in bom_files:
        if not os.path.exists(filepath):
            print(f"❌ Missing BOM file: {filepath}")
            sys.exit(1)
            
        with open(filepath, "r") as f:
            try:
                data = json.load(f)
            except Exception as e:
                print(f"❌ JSON Syntax error in {filepath}: {e}")
                sys.exit(1)
                
        subsystems = data.get("subsystems", [])
        print(f"📄 Checking {filepath}: {len(subsystems)} subsystems found.")
        
        for sub in subsystems:
            total_subsystems += 1
            sub_id = sub.get("id") or sub.get("name")
            components = sub.get("components", [])
            if not components:
                print(f"⚠️ Warning: Subsystem {sub_id} has zero components listed.")
                
            for comp in components:
                total_parts += 1
                pn = comp.get("part_number")
                mat = comp.get("material") or comp.get("alloy")
                qty = comp.get("quantity")
                if not pn or not mat or qty is None:
                    print(f"❌ Incomplete component spec in {sub_id}: {comp}")
                    sys.exit(1)
                    
    print(f"✅ Verified {total_subsystems} subsystems across {total_parts} physical parts.")
    print("✅ All hardware manufacturing specifications are structurally coherent.")

if __name__ == "__main__":
    verify_boms()
