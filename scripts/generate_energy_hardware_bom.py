import json
import os

def generate_volume_v_equipment_bom():
    os.makedirs("build/engineering_specs", exist_ok=True)
    
    bom = {
        "metadata": {
            "title": "Stratum Monograph Volume V — Primary Equipment & Manufacturing Specifications",
            "author": "Nicholas Charles Mynhardt",
            "affiliation": "Stratum Research Group",
            "date": "November 2026",
            "status": "Certified Production Blueprint"
        },
        "subsystems": [
            {
                "id": "SUB-FUSION-01",
                "name": "Compact Aneuronic Cusp Core & Confinement Assembly",
                "components": [
                    {
                        "part_number": "FUS-VESSEL-001",
                        "description": "Octagonal Inconel 718 UHV Vacuum Chamber (AMS 5596)",
                        "material": "Inconel 718 VAR / Electron-Beam Welded",
                        "quantity": 1,
                        "unit": "chamber",
                        "base_pressure_torr": 5e-9
                    },
                    {
                        "part_number": "FUS-COIL-002",
                        "description": "2G REBCO High-Field Cusp Coils (14.5 T, 20 K)",
                        "material": "YBCO/GdBCO on Hastelloy C-276 substrate with 50 µm Ag/Cu stabilizer",
                        "quantity": 8,
                        "unit": "coils",
                        "operating_current_a": 1850
                    },
                    {
                        "part_number": "FUS-NBI-003",
                        "description": "Dual-Source Negative Ion Neutral Beam Injector (220 keV)",
                        "material": "Molybdenum grids, OFHC copper neutralizer",
                        "quantity": 2,
                        "unit": "injectors",
                        "total_power_mw": 4.5
                    }
                ]
            },
            {
                "id": "SUB-TWDEC-02",
                "name": "Multi-Stage Direct Kinetic Traveling-Wave Decelerator",
                "components": [
                    {
                        "part_number": "DEC-EXP-001",
                        "description": "Conical Magnetic Expander Nozzle (14.5 T -> 0.05 T)",
                        "material": "SS316LN vacuum envelope, tungsten water-cooled armor",
                        "quantity": 8,
                        "unit": "nozzles",
                        "expansion_efficiency": 0.996
                    },
                    {
                        "part_number": "DEC-GRID-002",
                        "description": "4-Stage Electrostatic Collector Grid Arrays",
                        "material": "97% W - 3% Re tungsten-rhenium alloy wire mesh",
                        "quantity": 32,
                        "unit": "stages",
                        "optical_transparency": 0.985
                    },
                    {
                        "part_number": "DEC-MMC-003",
                        "description": "6.5 kV SiC Modular Multilevel Converter (HVDC step-down)",
                        "material": "Silicon Carbide semiconductors, oil-immersed polypropylene caps",
                        "quantity": 4,
                        "unit": "converters",
                        "electrical_efficiency": 0.982
                    }
                ]
            },
            {
                "id": "SUB-DESAL-03",
                "name": "Thermally Regenerable Forward Osmosis Desalination Unit",
                "components": [
                    {
                        "part_number": "DES-MEMB-001",
                        "description": "Monolayer Graphene-Oxide Composite Forward Osmosis Membranes",
                        "material": "Polyamide with GO nanosheets crosslinked",
                        "quantity": 120,
                        "unit": "modules",
                        "pure_water_flux_lmh": 68.5
                    },
                    {
                        "part_number": "DES-ERD-002",
                        "description": "Ceramic Rotary Isobaric Energy Recovery Device",
                        "material": "Sintered high-purity Al2O3 (99.9%)",
                        "quantity": 6,
                        "unit": "rotors",
                        "transfer_efficiency": 0.984
                    }
                ]
            }
        ]
    }
    
    out_path = "build/engineering_specs/volume_v_equipment_bom.json"
    with open(out_path, "w") as f:
        json.dump(bom, f, indent=2)
    print(f"✅ Generated Stratum Volume V Hardware Engineering BOM: {out_path}")

if __name__ == "__main__":
    generate_volume_v_equipment_bom()
