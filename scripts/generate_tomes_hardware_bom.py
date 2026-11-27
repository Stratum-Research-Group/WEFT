import json
import os

def generate_tomes_hardware_bom():
    os.makedirs("build/engineering_specs", exist_ok=True)
    
    bom = {
        "metadata": {
            "title": "Stratum Monograph Volumes VI-XI — Scientific & Industrial Hardware BOM",
            "author": "Nicholas Charles Mynhardt",
            "affiliation": "Stratum Research Group",
            "date": "November 2026",
            "status": "Production-Certified Baseline"
        },
        "subsystems": [
            {
                "id": "TOME-VI-PHYSICS",
                "name": "Continuum Fluid & Magnetohydrodynamic Systems",
                "components": [
                    {
                        "part_number": "V6-PROD-01",
                        "description": "Super-Cavitating Subsea Boundary Layer Gas Injector",
                        "material": "Titanium Grade 5 (Ti-6Al-4V) with hydrophobic ceramic coating",
                        "quantity": 4,
                        "unit": "injectors",
                        "cavitation_number": 0.008
                    },
                    {
                        "part_number": "V6-PROD-03",
                        "description": "Continuous AC MHD Molten Metal Conduction Pump",
                        "material": "Incoloy 800HT duct with Si3N4 ceramic liner, NdFeB/HTS magnet",
                        "quantity": 2,
                        "unit": "pumps",
                        "operating_temp_c": 650
                    }
                ]
            },
            {
                "id": "TOME-VII-RELATIVITY",
                "name": "Precision Relativistic Metrology & Gravimetry",
                "components": [
                    {
                        "part_number": "V7-PROD-01",
                        "description": "Cold-Atom Rubidium-87 Interferometric Gravimeter",
                        "material": "Non-magnetic titanium vacuum cell, Pyrex optical windows",
                        "quantity": 1,
                        "unit": "unit",
                        "sensitivity_ugal_per_roothz": 5.0
                    },
                    {
                        "part_number": "V7-PROD-02",
                        "description": "Strontium-87 Optical Lattice Neutral Atom Clock",
                        "material": "Ultra-low expansion (ULE) glass cavity, Ti vacuum housing",
                        "quantity": 1,
                        "unit": "clock",
                        "fractional_frequency_uncertainty": 1e-19
                    }
                ]
            },
            {
                "id": "TOME-VIII-QUANTUM",
                "name": "Quantum Sensors & Single-Photon Metrology",
                "components": [
                    {
                        "part_number": "V8-PROD-01",
                        "description": "15 dB Squeezed-Light Source Parametric Down-Converter",
                        "material": "Periodically poled potassium titanyl phosphate (PPKTP) crystal",
                        "quantity": 2,
                        "unit": "modules",
                        "squeezing_db": 15.2
                    },
                    {
                        "part_number": "V8-PROD-02",
                        "description": "Optically Pumped Rubidium-87 Magnetometer (OPM) Sensor",
                        "material": "Micro-fabricated glass-silicon vapor cell, VCSEL laser diode",
                        "quantity": 64,
                        "unit": "sensors",
                        "magnetic_sensitivity_ft_per_roothz": 9.5
                    }
                ]
            },
            {
                "id": "TOME-IX-ADV-QUANTUM",
                "name": "Topological Matter & Quantum Hall Standards",
                "components": [
                    {
                        "part_number": "V9-PROD-01",
                        "description": "Epitaxial Graphene Quantum Hall Resistance Standard",
                        "material": "Monolayer graphene on semi-insulating 4H-SiC substrate",
                        "quantity": 5,
                        "unit": "chips",
                        "quantized_resistance_ohm": 25812.807
                    },
                    {
                        "part_number": "V9-PROD-03",
                        "description": "Bi2Se3 Topological Insulator Terahertz Waveguide",
                        "material": "Single-crystal Bismuth Selenide with gold coplanar strips",
                        "quantity": 10,
                        "unit": "waveguides",
                        "bandwidth_thz": "0.1-10.0"
                    }
                ]
            },
            {
                "id": "TOME-X-BIOLOGY",
                "name": "Molecular Kinetics & Biophysical Instrumentation",
                "components": [
                    {
                        "part_number": "V10-PROD-01",
                        "description": "Continuous Surface Plasmon Resonance (SPR) Sensor Chip",
                        "material": "BK7 glass slide with 50 nm gold film and carboxylated dextran",
                        "quantity": 50,
                        "unit": "sensor_chips",
                        "baseline_noise_ru": 0.02
                    },
                    {
                        "part_number": "V10-PROD-03",
                        "description": "Differential Power Isothermal Titration Calorimeter (ITC)",
                        "material": "Hastelloy C-276 coin cells, Peltier thermoelectric elements",
                        "quantity": 1,
                        "unit": "instrument",
                        "detection_limit_nw": 10.0
                    }
                ]
            },
            {
                "id": "TOME-XI-ADV-BIOLOGY",
                "name": "Synthetic Genomics & Cell-Free Foundries",
                "components": [
                    {
                        "part_number": "V11-PROD-01",
                        "description": "Microfluidic Continuous Cell-Free Expression Reactor",
                        "material": "Polydimethylsiloxane (PDMS) / Glass chip with PTFE tubing",
                        "quantity": 20,
                        "unit": "chips",
                        "protein_yield_mg_per_ml": 8.5
                    },
                    {
                        "part_number": "V11-PROD-02",
                        "description": "Silicon Micro-Electroporation Primary Cell Transfection Array",
                        "material": "Micro-machined silicon wafer with gold-plated micro-pores",
                        "quantity": 100,
                        "unit": "arrays",
                        "cell_viability_percentage": 96.2
                    }
                ]
            }
        ]
    }
    
    out_path = "build/engineering_specs/tomes_hardware_bom.json"
    with open(out_path, "w") as f:
        json.dump(bom, f, indent=2)
    print(f"✅ Generated Tomes VI-XI Hardware Engineering BOM: {out_path}")

if __name__ == "__main__":
    generate_tomes_hardware_bom()
