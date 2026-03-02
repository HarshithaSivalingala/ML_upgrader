"""
Agentic file upgrader with tier system.
MODIFIED: Added AST transformations (Tier 2) and RAG (Tier 3)
"""
import os
import re
import sys
from pathlib import Path
from typing import Dict

if __package__ is None or __package__ == "":
    _CURRENT_DIR = Path(__file__).resolve().parent
    _ROOT_DIR = _CURRENT_DIR.parent
    _ROOT_STR = str(_ROOT_DIR)
    if _ROOT_STR not in sys.path:
        sys.path.insert(0, _ROOT_STR)
    import src.llm_interface as llm_interface  # type: ignore
    import src.report_generator as report_generator  # type: ignore
    import src.utils as utils  # type: ignore
    import src.validator as validator  # type: ignore
else:
    from . import llm_interface, report_generator, utils, validator

# ═══════════════════════════════════════════════════════════
# NEW IMPORTS - Add these
# ═══════════════════════════════════════════════════════════
# try:
#     from src.transformers import (
#         TensorFlowASTTransformer
#         # PyTorchASTTransformer,
#         # NumPyASTTransformer
#     )
#     from src.services import RAGService
#     TRANSFORMERS_AVAILABLE = True
# except ImportError:
#     print("⚠️ Warning: Transformers/RAG not available. Install: pip install astor")
#     TRANSFORMERS_AVAILABLE = False

try:
    from src.transformers import TensorFlowASTTransformer, PyTorchASTTransformer
    from src.services import RAGService
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TensorFlowASTTransformer = None  # ← ADD THIS
    PyTorchASTTransformer = None
    RAGService = None  # ← ADD THIS
    TRANSFORMERS_AVAILABLE = False
    print("helooooooooo")




# ═══════════════════════════════════════════════════════════
# NEW HELPER FUNCTION - Add this
# ═══════════════════════════════════════════════════════════
def _detect_framework(code: str) -> str:
    """Detect ML framework from code."""
    forced_focus = (os.getenv("ML_UPGRADER_FRAMEWORK_FOCUS") or "").strip().lower()
    if forced_focus in {"tensorflow", "pytorch", "opencv", "numpy"}:
        return forced_focus

    code_lower = code.lower()
    
    if 'tensorflow' in code_lower or 'import tensorflow as tf' in code_lower or 'tf.' in code_lower:
        return 'tensorflow'
    elif 'torch' in code_lower or 'import torch' in code_lower:
        return 'pytorch'
    elif 'cv2' in code_lower or 'import cv2' in code_lower:
        return 'opencv'
    elif 'numpy' in code_lower or 'import np' in code_lower:
        return 'numpy'
    
    return 'unknown'


def upgrade_file(input_path: str, output_path: str):
    """
    Upgrade a single file with MULTI-TIER approach:
    Tier 1: Official tool (tf_upgrade_v2)
    Tier 2: AST transformations (NEW - free, fast)
    Tier 3: RAG + LLM (NEW - smart, cheap)
    """
    
    MAX_RETRIES = int(os.getenv("ML_UPGRADER_MAX_RETRIES", "5"))
    
    if not os.path.exists(input_path):
        return report_generator.FileUpgradeResult(
            file_path=input_path,
            success=False,
            attempts=0,
            api_changes=[],
            error="Input file not found"
        )

    skip_reason = utils.should_skip_for_upgrade(input_path)
    if skip_reason:
        print(f"ℹ️ Skipping {input_path}: {skip_reason}")
        return report_generator.FileUpgradeResult(
            file_path=input_path,
            success=False,
            attempts=0,
            api_changes=[],
            error=skip_reason
        )
    
    old_code = utils.read_file(input_path)
    
    # Detect framework first.
    framework = _detect_framework(old_code)

    # ═══════════════════════════════════════════════════════════
    # TIER 1: Official Tool (TensorFlow only)
    # ═══════════════════════════════════════════════════════════
    if framework == "tensorflow":
        print(f"🔧 Tier 1: Official tf_upgrade_v2 on {input_path}...")
        preprocessed_code = utils.preprocess_with_official_tool(old_code)
        if preprocessed_code != old_code:
            print(f"✅ Official tool made conversions")
            current_code = preprocessed_code
        else:
            print(f"ℹ️ Official tool made no changes")
            current_code = old_code
    else:
        print(f"🔧 Tier 1: Skipping tf_upgrade_v2 for framework={framework}")
        current_code = old_code

    # ═══════════════════════════════════════════════════════════
    # TIER 2: AST Transformations (NEW!)
    # ═══════════════════════════════════════════════════════════
    if TRANSFORMERS_AVAILABLE:
        print(f"🔄 Tier 2: AST transformations...")
        
        if framework != 'unknown':
            print(f"  Detected framework: {framework}")
            
            # Choose transformer
            transformers = {
                'tensorflow': TensorFlowASTTransformer({}) if TensorFlowASTTransformer else None,
                'pytorch': PyTorchASTTransformer({}) if PyTorchASTTransformer else None,
                # 'numpy': NumPyASTTransformer({})
            }
            
            transformer = transformers.get(framework)
            
            if transformer:
                try:
                    ast_code, ast_changes = transformer.transform(current_code)
                    
                    if ast_changes:
                        print(f"✅ AST applied {len(ast_changes)} changes:")
                        for change in ast_changes[:3]:  # Show first 3
                            print(f"   • {change}")
                        if len(ast_changes) > 3:
                            print(f"   ... and {len(ast_changes) - 3} more")
                        
                        current_code = ast_code
                        
                        # Validate AST result
                        utils.write_file(output_path, current_code)
                        is_valid, error = validator.validate_code(output_path, run_runtime=False)
                        
                        if is_valid:
                            # ✅ SUCCESS - No LLM needed!
                            print(f"✅ {input_path} upgraded with AST only (FREE, 0 LLM calls!)")
                            
                            diff = utils.generate_diff(
                                old_code,
                                current_code,
                                os.path.basename(input_path)
                            )
                            
                            return report_generator.FileUpgradeResult(
                                file_path=input_path,
                                success=True,
                                attempts=0,  # Zero LLM attempts!
                                api_changes=ast_changes,
                                diff=diff
                            )
                        else:
                            print(f"⚠️ AST validation failed, continuing to LLM: {error}")
                    else:
                        print(f"  No AST changes applicable")
                
                except Exception as e:
                    print(f"⚠️ AST transformation failed: {e}")
    
    # ═══════════════════════════════════════════════════════════
    # TIER 3: RAG + LLM (MODIFIED from original)
    # ═══════════════════════════════════════════════════════════
    print(f"🤖 Tier 3: LLM refinement...")
    
    # Initialize RAG service
    rag = None
    if TRANSFORMERS_AVAILABLE:
        try:
            rag = RAGService()
            print(f"  RAG service initialized")
        except Exception as e:
            print(f"  ⚠️ RAG unavailable: {e}")
    
    error = None
    
    # Pre-check validation
    try:
        precheck_valid, precheck_error = validator.validate_code(input_path, run_runtime=False)
        if not precheck_valid:
            error = precheck_error
    except Exception as exc:
        error = str(exc)

    # Retry loop
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # Build prompt - use RAG if available
            if rag and framework != 'unknown':
                # Get relevant examples
                examples = rag.retrieve_examples(current_code, framework, top_k=3)
                
                if examples:
                    print(f"  📚 Attempt {attempt}: Using {len(examples)} RAG examples")
                    for ex in examples[:2]:  # Show first 2
                        sim = ex.get('similarity', 0)
                        print(f"     • {ex['pattern']} (similarity: {sim:.2f})")
                    
                    # Use RAG-enhanced prompt
                    prompt = utils.build_migration_prompt(
                        code=current_code,
                        error=error,
                        examples=examples,
                        framework=framework,
                    )
                else:
                    print(f"  ℹ️ Attempt {attempt}: No RAG examples, using full guide")
                    prompt = utils.build_migration_prompt(
                        code=current_code,
                        error=error,
                        framework=framework,
                    )
            else:
                # Fallback to original prompt
                print(f"  ℹ️ Attempt {attempt}: Using full guide (RAG unavailable)")
                prompt = utils.build_migration_prompt(
                    code=current_code,
                    error=error,
                    framework=framework,
                )
            
            # Call LLM
            response = llm_interface.call_llm(prompt)
            new_code = clean_llm_response(response)

            # Validate response
            stripped_code = new_code.strip()
            if not stripped_code:
                error = "LLM returned empty response"
                print(f"⚠️ Attempt {attempt} error: {error}")
                continue

            apology_prefixes = ("i'm sorry", "im sorry", "sorry", "i cannot", "i can't")
            if stripped_code.lower().startswith(apology_prefixes) or stripped_code.startswith("# upgraded code here"):
                error = "LLM returned placeholder text"
                print(f"⚠️ Attempt {attempt} error: {error}")
                continue

            # Write and validate
            utils.write_file(output_path, new_code)
            is_valid, error = validator.validate_code(output_path, run_runtime=False)
            
            if is_valid:
                # ✅ SUCCESS!
                print(f"✅ {input_path} upgraded in {attempt} LLM attempts")
                
                # Learn from success (if RAG available)
                if rag and framework != 'unknown':
                    try:
                        rag.add_example(
                            before=current_code,
                            after=new_code,
                            pattern=f"learned_{framework}",
                            framework=framework,
                            description=f"Learned from {os.path.basename(input_path)}"
                        )
                        print(f"  📚 Learned new pattern for future use")
                    except Exception as e:
                        print(f"  ⚠️ Failed to save learning: {e}")
                
                # Generate result
                api_changes = utils.extract_api_changes(old_code, new_code)
                diff = utils.generate_diff(old_code, new_code, os.path.basename(input_path))
                
                return report_generator.FileUpgradeResult(
                    file_path=input_path,
                    success=True,
                    attempts=attempt,
                    api_changes=api_changes,
                    diff=diff
                )
            
            # Validation failed, retry
            current_code = new_code
            print(f"⚠️ Attempt {attempt} failed: {error}")
            
        except Exception as e:
            error = str(e)
            print(f"⚠️ Attempt {attempt} error: {error}")

    # All attempts failed
    print(f"❌ Failed after {MAX_RETRIES} attempts")
    
    return report_generator.FileUpgradeResult(
        file_path=input_path,
        success=False,
        attempts=MAX_RETRIES,
        api_changes=[],
        error=error or "Maximum retries exceeded"
    )


def upgrade_file_with_context(
    input_path: str, 
    output_path: str,
    dependency_context: Dict[str, str]
) -> report_generator.FileUpgradeResult:
    """
    Upgrade with dependency context.
    MODIFIED: Added AST and RAG tiers.
    """
    
    MAX_RETRIES = int(os.getenv("ML_UPGRADER_MAX_RETRIES", "5"))
    
    if not os.path.exists(input_path):
        return report_generator.FileUpgradeResult(
            file_path=input_path,
            success=False,
            attempts=0,
            api_changes=[],
            error="Input file not found"
        )

    skip_reason = utils.should_skip_for_upgrade(input_path)
    if skip_reason:
        print(f"ℹ️ Skipping {input_path}: {skip_reason}")
        return report_generator.FileUpgradeResult(
            file_path=input_path,
            success=False,
            attempts=0,
            api_changes=[],
            error=skip_reason
        )
    
    old_code = utils.read_file(input_path)
    
    # ═══════════════════════════════════════════════════════════
    # TIER 1: Official Tool
    # ═══════════════════════════════════════════════════════════
    framework = _detect_framework(old_code)

    if framework == "tensorflow":
        print(f"🔧 Tier 1: Official tf_upgrade_v2 on {input_path}...")
        preprocessed_code = utils.preprocess_with_official_tool(old_code)
        if preprocessed_code != old_code:
            print(f"✅ Official tool made conversions")
            current_code = preprocessed_code
        else:
            print(f"ℹ️ Official tool made no changes")
            current_code = old_code
    else:
        print(f"🔧 Tier 1: Skipping tf_upgrade_v2 for framework={framework}")
        current_code = old_code

    # ═══════════════════════════════════════════════════════════
    # TIER 2: AST Transformations (NEW!)
    # ═══════════════════════════════════════════════════════════
    if TRANSFORMERS_AVAILABLE:
        print(f"🔄 Tier 2: AST transformations...")
        
        if framework != 'unknown':
            print(f"  Detected: {framework}")
            
            transformers = {
                'tensorflow': TensorFlowASTTransformer({}) if TensorFlowASTTransformer else None,
                'pytorch': PyTorchASTTransformer({}) if PyTorchASTTransformer else None,
                # 'numpy': NumPyASTTransformer({})
            }
            
            transformer = transformers.get(framework)
            
            if transformer:
                try:
                    ast_code, ast_changes = transformer.transform(current_code)
                    
                    if ast_changes:
                        print(f"✅ AST: {len(ast_changes)} changes")
                        current_code = ast_code
                        
                        # Validate
                        utils.write_file(output_path, current_code)
                        is_valid, error = validator.validate_code(output_path, run_runtime=False)
                        
                        if is_valid:
                            print(f"✅ {input_path} upgraded with AST only!")
                            
                            diff = utils.generate_diff(
                                old_code,
                                current_code,
                                os.path.basename(input_path)
                            )
                            
                            return report_generator.FileUpgradeResult(
                                file_path=input_path,
                                success=True,
                                attempts=0,
                                api_changes=ast_changes,
                                diff=diff
                            )
                
                except Exception as e:
                    print(f"⚠️ AST failed: {e}")
    
    # ═══════════════════════════════════════════════════════════
    # TIER 3: RAG + LLM with Context
    # ═══════════════════════════════════════════════════════════
    print(f"🤖 Tier 3: LLM with dependency context...")
    
    rag = None
    if TRANSFORMERS_AVAILABLE:
        try:
            rag = RAGService()
        except:
            pass
    
    error = None

    # Pre-check
    try:
        precheck_valid, precheck_error = validator.validate_code(input_path, run_runtime=False)
        if not precheck_valid:
            error = precheck_error
    except Exception as exc:
        error = str(exc)

    # Retry loop with context
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # Build prompt with context + RAG
            if rag and framework != 'unknown':
                examples = rag.retrieve_examples(current_code, framework, top_k=3)
                
                if examples:
                    print(f"  📚 Attempt {attempt}: Using RAG + context")
                    prompt = utils.build_migration_prompt(
                        code=current_code,
                        error=error,
                        dependency_context=dependency_context,
                        examples=examples,
                        framework=framework,
                    )
                else:
                    prompt = utils.build_migration_prompt(
                        code=current_code,
                        error=error,
                        dependency_context=dependency_context,
                        framework=framework,
                    )
            else:
                prompt = utils.build_migration_prompt(
                    code=current_code,
                    error=error,
                    dependency_context=dependency_context,
                    framework=framework,
                )
            
            response = llm_interface.call_llm(prompt)
            new_code = clean_llm_response(response)

            # Validate
            stripped_code = new_code.strip()
            if not stripped_code:
                error = "Empty response"
                continue

            apology_prefixes = ("i'm sorry", "im sorry", "sorry", "i cannot", "i can't")
            if stripped_code.lower().startswith(apology_prefixes):
                error = "Placeholder text"
                continue

            utils.write_file(output_path, new_code)
            is_valid, error = validator.validate_code(output_path, run_runtime=False)
            
            if is_valid:
                print(f"✅ {input_path} upgraded in {attempt} attempts")
                
                # Learn from success
                if rag and framework != 'unknown':
                    try:
                        rag.add_example(
                            before=current_code,
                            after=new_code,
                            pattern=f"learned_{framework}_ctx",
                            framework=framework,
                            description=f"Context-aware: {os.path.basename(input_path)}"
                        )
                    except:
                        pass
                
                api_changes = utils.extract_api_changes(old_code, new_code)
                diff = utils.generate_diff(old_code, new_code, os.path.basename(input_path))
                
                return report_generator.FileUpgradeResult(
                    file_path=input_path,
                    success=True,
                    attempts=attempt,
                    api_changes=api_changes,
                    diff=diff
                )
            
            current_code = new_code
            print(f"⚠️ Attempt {attempt} failed: {error}")
            
        except Exception as e:
            error = str(e)
            print(f"⚠️ Attempt {attempt} error: {error}")

    print(f"❌ Failed after {MAX_RETRIES} attempts")
    
    return report_generator.FileUpgradeResult(
        file_path=input_path,
        success=False,
        attempts=MAX_RETRIES,
        api_changes=[],
        error=error or "Maximum retries exceeded"
    )


def clean_llm_response(response: str) -> str:
    """Extract Python code from LLM response."""
    match = re.search(r"```python\s*(.*?)```", response, re.DOTALL)
    if match:
        return match.group(1).strip()
    return response.strip()
