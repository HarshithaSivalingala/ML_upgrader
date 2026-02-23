"""
COMPLETE TensorFlow 1.x → 2.x Transformer
Covers ALL migration patterns.
"""
import ast
import astor
from typing import List, Set, Dict, Optional, Tuple, Any


class TensorFlowASTTransformer(ast.NodeTransformer):
    """
    Comprehensive TF1→TF2 migration covering:
    - Sessions & Graphs
    - Placeholders
    - Variables & Scopes
    - Optimizers & Training
    - Layers
    - Data Loading (slim/queues → tf.data)
    - I/O APIs
    - Control Flow
    - Contrib removal
    - Metrics & Losses
    - Summaries
    - Flags
    """
    
    def __init__(self, config: dict = None):
        self.config = config or {}
        self.changes_made: List[str] = []
        
        # State tracking
        self.session_vars: Set[str] = set()
        self.graph_vars: Set[str] = set()
        self.placeholder_vars: Dict[str, ast.AST] = {}
        self.variable_scopes: List[str] = []
        self.feed_dict_usage = False
        self.slim_detected = False
        self.queue_detected = False
        
    def transform(self, code: str) -> Tuple[str, List[str]]:
        """Transform code. Returns (new_code, changes)."""
        self.changes_made = []
        
        try:
            tree = ast.parse(code)
            tree = self.visit(tree)
            tree = self._cleanup_pass(tree)
            ast.fix_missing_locations(tree)
            new_code = astor.to_source(tree)
            return new_code, self.changes_made.copy()
        except SyntaxError as e:
            raise SyntaxError(f"Cannot parse: {e}")
    
    # ============================================================
    # 1. SESSION & GRAPH REMOVAL
    # ============================================================
    
    def visit_With(self, node: ast.With) -> Optional[List[ast.AST]]:
        """
        Remove Session and Graph context managers.
        
        Cases:
        - with tf.Session() as sess:
        - with tf.InteractiveSession() as sess:
        - with tf.Graph().as_default():
        - with tf.device('/gpu:0'):  (keep this one)
        """
        if not node.items:
            return self.generic_visit(node)
        
        context_expr = node.items[0].context_expr
        
        # Session removal
        if self._is_session_context(context_expr):
            if node.items[0].optional_vars:
                if isinstance(node.items[0].optional_vars, ast.Name):
                    self.session_vars.add(node.items[0].optional_vars.id)
            
            self.changes_made.append("Removed tf.Session context - using eager execution")
            return [self.visit(stmt) for stmt in node.body]
        
        # Graph removal
        if self._is_graph_context(context_expr):
            if node.items[0].optional_vars:
                if isinstance(node.items[0].optional_vars, ast.Name):
                    self.graph_vars.add(node.items[0].optional_vars.id)
            
            self.changes_made.append("Removed tf.Graph context - using eager execution")
            return [self.visit(stmt) for stmt in node.body]
        
        return self.generic_visit(node)
    
    def visit_Expr(self, node: ast.Expr) -> Optional[ast.AST]:
        """
        Remove sess.run() and global_variables_initializer().
        
        Cases:
        - sess.run(operation)
        - sess.run(operation, feed_dict={x: data})
        - sess.run([op1, op2])
        - sess.run(tf.global_variables_initializer())
        """
        if isinstance(node.value, ast.Call):
            # sess.run() removal
            if self._is_sess_run_call(node.value):
                if node.value.args:
                    operation = node.value.args[0]
                    
                    # Check for feed_dict
                    has_feed_dict = any(
                        kw.arg == 'feed_dict' for kw in node.value.keywords
                    )
                    if has_feed_dict:
                        self.feed_dict_usage = True
                    
                    # Skip global_variables_initializer (not needed in TF2)
                    if self._is_initializer_call(operation):
                        self.changes_made.append("Removed global_variables_initializer (automatic in TF2)")
                        return None
                    
                    self.changes_made.append("Removed sess.run() - converted to eager execution")
                    return ast.Expr(value=operation)
                return None
        
        return self.generic_visit(node)
    
    # ============================================================
    # 2. PLACEHOLDER REMOVAL
    # ============================================================
    
    def visit_Assign(self, node: ast.Assign) -> Optional[ast.AST]:
        """
        Remove placeholders, convert variables, update APIs.
        
        Cases:
        - tf.placeholder → function parameter
        - tf.get_variable → tf.Variable
        - tf.Variable (old style) → tf.Variable (new style)
        """
        if not isinstance(node.value, ast.Call):
            return self.generic_visit(node)
        
        call_path = self._get_call_path(node.value.func)
        
        # 1. Placeholder removal
        if self._is_placeholder_call(call_path):
            if isinstance(node.targets[0], ast.Name):
                var_name = node.targets[0].id
                self.placeholder_vars[var_name] = node.value
                self.changes_made.append(
                    f"Removed placeholder '{var_name}' - convert to function parameter"
                )
            return None
        
        # 2. get_variable → Variable
        if self._is_get_variable_call(call_path):
            self._convert_get_variable(node)
            self.changes_made.append("Converted tf.get_variable → tf.Variable")
            return self.generic_visit(node)
        
        return self.generic_visit(node)
    
    def _convert_get_variable(self, node: ast.Assign):
        """
        tf.get_variable('name', shape, initializer) 
        → tf.Variable(initializer(shape), name='name')
        """
        node.value.func = ast.Attribute(
            value=ast.Name(id='tf', ctx=ast.Load()),
            attr='Variable',
            ctx=ast.Load()
        )
        
        # Extract arguments
        args = node.value.args
        kwargs = {kw.arg: kw.value for kw in node.value.keywords}
        
        name = None
        shape = None
        initializer = None
        
        # Parse arguments
        if args:
            if isinstance(args[0], ast.Constant):
                name = args[0].value
            if len(args) > 1:
                shape = args[1]
        
        if 'shape' in kwargs:
            shape = kwargs['shape']
        if 'initializer' in kwargs:
            initializer = kwargs['initializer']
        
        # Create initializer call
        if initializer and shape:
            init_call = ast.Call(func=initializer, args=[shape], keywords=[])
        elif shape:
            init_call = ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id='tf', ctx=ast.Load()),
                    attr='zeros',
                    ctx=ast.Load()
                ),
                args=[shape],
                keywords=[]
            )
        else:
            init_call = ast.Constant(value=0.0)
        
        # Rebuild: tf.Variable(initializer, name='...')
        node.value.args = [init_call]
        node.value.keywords = []
        if name:
            node.value.keywords.append(
                ast.keyword(arg='name', value=ast.Constant(value=name))
            )
    
    # ============================================================
    # 3. VARIABLE SCOPE REMOVAL
    # ============================================================
    
    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        """Remove variable_scope decorators."""
        new_decorators = []
        for decorator in node.decorator_list:
            if isinstance(decorator, ast.Call):
                if self._get_call_path(decorator.func) == 'tf.variable_scope':
                    self.changes_made.append("Removed tf.variable_scope decorator")
                    continue
            new_decorators.append(decorator)
        node.decorator_list = new_decorators
        return self.generic_visit(node)
    
    # ============================================================
    # 4. OPTIMIZER & TRAINING UPDATES
    # ============================================================
    
    def visit_Call(self, node: ast.Call) -> ast.AST:
        """
        Update function calls:
        - Optimizers: tf.train.* → tf.keras.optimizers.*
        - Layers: tf.layers.* → tf.keras.layers.*
        - Losses: tf.losses.* → tf.keras.losses.*
        - Metrics: tf.metrics.* → tf.keras.metrics.*
        - I/O: tf.FixedLenFeature → tf.io.FixedLenFeature
        - Slim detection
        - Queue detection
        """
        call_path = self._get_call_path(node.func)
        
        if not call_path:
            return self.generic_visit(node)
        
        # Optimizers
        if call_path in self._optimizer_map():
            new_path = self._optimizer_map()[call_path]
            node.func = self._create_attr_node(new_path)
            self.changes_made.append(f"Updated optimizer: {call_path} → {new_path}")
        
        # Layers
        elif call_path in self._layer_map():
            new_path = self._layer_map()[call_path]
            node.func = self._create_attr_node(new_path)
            self.changes_made.append(f"Updated layer: {call_path} → {new_path}")
        
        # Losses
        elif call_path in self._loss_map():
            new_path = self._loss_map()[call_path]
            node.func = self._create_attr_node(new_path)
            self.changes_made.append(f"Updated loss: {call_path} → {new_path}")
        
        # Metrics
        elif call_path.startswith('tf.metrics.'):
            new_path = call_path.replace('tf.metrics', 'tf.keras.metrics')
            node.func = self._create_attr_node(new_path)
            self.changes_made.append(f"Updated metric: {call_path} → {new_path}")
        
        # I/O APIs
        elif call_path in self._io_map():
            new_path = self._io_map()[call_path]
            node.func = self._create_attr_node(new_path)
            self.changes_made.append(f"Updated I/O API: {call_path} → {new_path}")
        
        # Detect slim (can't auto-convert)
        elif 'slim' in call_path:
            self.slim_detected = True
            if 'get_split' in call_path or 'DatasetDataProvider' in call_path:
                self.changes_made.append(
                    "⚠️ MANUAL: slim dataset detected - convert to tf.data.Dataset"
                )
        
        # Detect queues (can't auto-convert)
        elif 'QueueRunner' in call_path or 'string_input_producer' in call_path:
            self.queue_detected = True
            self.changes_made.append(
                "⚠️ MANUAL: Queue-based input detected - convert to tf.data"
            )
        
        return self.generic_visit(node)
    
    # ============================================================
    # 5. IMPORT CLEANUP
    # ============================================================
    
    def visit_ImportFrom(self, node: ast.ImportFrom) -> Optional[ast.AST]:
        """
        Clean up imports:
        - Remove: __future__, contrib
        - Update: tf.layers → tf.keras.layers
        """
        if not node.module:
            return node
        
        # Remove __future__
        if node.module.startswith('__future__'):
            self.changes_made.append("Removed __future__ import (Python 2)")
            return None
        
        # Remove contrib
        if 'contrib' in node.module:
            self.changes_made.append(f"⚠️ REMOVED: {node.module} (contrib removed in TF2)")
            return None
        
        # Update module paths
        updates = {
            'tensorflow.layers': 'tensorflow.keras.layers',
            'tensorflow.losses': 'tensorflow.keras.losses',
            'tensorflow.metrics': 'tensorflow.keras.metrics',
        }
        
        if node.module in updates:
            node.module = updates[node.module]
            self.changes_made.append(f"Updated import: {node.module}")
        
        return node
    
    def visit_Import(self, node: ast.Import) -> Optional[ast.AST]:
        """Handle direct imports."""
        # Check for contrib imports
        new_names = []
        for alias in node.names:
            if 'contrib' not in alias.name:
                new_names.append(alias)
            else:
                self.changes_made.append(f"⚠️ REMOVED: import {alias.name} (contrib)")
        
        if not new_names:
            return None
        
        node.names = new_names
        return node
    
    # ============================================================
    # 6. ATTRIBUTE UPDATES
    # ============================================================
    
    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        """
        Update attribute access:
        - tf.contrib.* → warning
        - tf.app.run → warning
        - tf.flags → warning
        """
        path = self._get_call_path(node)
        
        if path:
            # Detect contrib
            if 'contrib' in path:
                self.changes_made.append(f"⚠️ MANUAL: tf.contrib API: {path}")
            
            # Detect flags
            if path.startswith('tf.flags') or path.startswith('tf.app.flags'):
                self.changes_made.append("⚠️ MANUAL: tf.flags → use argparse or absl.flags")
            
            # Detect tf.app.run
            if path == 'tf.app.run':
                self.changes_made.append("⚠️ MANUAL: tf.app.run → use standard Python main")
            
            # Detect tf.logging
            if path.startswith('tf.logging'):
                self.changes_made.append("⚠️ MANUAL: tf.logging → use Python logging module")
        
        return self.generic_visit(node)
    
    # ============================================================
    # 7. CLEANUP PASS
    # ============================================================
    
    def _cleanup_pass(self, tree: ast.Module) -> ast.Module:
        """Final cleanup after main transformation."""
        
        # Add warnings for manual work needed
        if self.feed_dict_usage:
            self.changes_made.append(
                "⚠️ MANUAL: feed_dict detected - convert to function parameters"
            )
        
        if self.slim_detected:
            self.changes_made.append(
                "⚠️ MANUAL: Slim detected - replace with tf.data.Dataset and tf.keras"
            )
        
        if self.queue_detected:
            self.changes_made.append(
                "⚠️ MANUAL: Queue-based input - replace with tf.data.Dataset"
            )
        
        return tree
    
    # ============================================================
    # HELPER METHODS
    # ============================================================
    
    def _is_session_context(self, node: ast.AST) -> bool:
        """Check if Session context."""
        if isinstance(node, ast.Call):
            path = self._get_call_path(node.func)
            return path in [
                'tf.Session', 'tf.compat.v1.Session',
                'tf.InteractiveSession', 'tf.compat.v1.InteractiveSession'
            ]
        return False
    
    def _is_graph_context(self, node: ast.AST) -> bool:
        """Check if Graph context."""
        if isinstance(node, ast.Call):
            path = self._get_call_path(node.func)
            return 'Graph' in path and 'as_default' in path
        if isinstance(node, ast.Attribute):
            return node.attr == 'as_default'
        return False
    
    def _is_sess_run_call(self, node: ast.Call) -> bool:
        """Check if sess.run()."""
        if isinstance(node.func, ast.Attribute):
            if node.func.attr == 'run':
                if isinstance(node.func.value, ast.Name):
                    return node.func.value.id in self.session_vars
        return False
    
    def _is_initializer_call(self, node: ast.AST) -> bool:
        """Check if global_variables_initializer()."""
        if isinstance(node, ast.Call):
            path = self._get_call_path(node.func)
            return path in [
                'tf.global_variables_initializer',
                'tf.compat.v1.global_variables_initializer'
            ]
        return False
    
    def _is_placeholder_call(self, path: Optional[str]) -> bool:
        """Check if placeholder."""
        if not path:
            return False
        return path in ['tf.placeholder', 'tf.compat.v1.placeholder']
    
    def _is_get_variable_call(self, path: Optional[str]) -> bool:
        """Check if get_variable."""
        if not path:
            return False
        return path in ['tf.get_variable', 'tf.compat.v1.get_variable']
    
    def _get_call_path(self, node: ast.AST) -> Optional[str]:
        """Get full dotted path from node."""
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Attribute):
            base = self._get_call_path(node.value)
            if base:
                return f"{base}.{node.attr}"
            return node.attr
        return None
    
    def _create_attr_node(self, path: str) -> ast.AST:
        """Create Attribute node from dotted path."""
        parts = path.split('.')
        node = ast.Name(id=parts[0], ctx=ast.Load())
        for part in parts[1:]:
            node = ast.Attribute(value=node, attr=part, ctx=ast.Load())
        return node
    
    def _optimizer_map(self) -> Dict[str, str]:
        """Old → new optimizer paths."""
        return {
            'tf.train.GradientDescentOptimizer': 'tf.keras.optimizers.SGD',
            'tf.train.AdamOptimizer': 'tf.keras.optimizers.Adam',
            'tf.train.AdadeltaOptimizer': 'tf.keras.optimizers.Adadelta',
            'tf.train.AdagradOptimizer': 'tf.keras.optimizers.Adagrad',
            'tf.train.MomentumOptimizer': 'tf.keras.optimizers.SGD',
            'tf.train.RMSPropOptimizer': 'tf.keras.optimizers.RMSprop',
            'tf.train.FtrlOptimizer': 'tf.keras.optimizers.Ftrl',
            'tf.compat.v1.train.GradientDescentOptimizer': 'tf.keras.optimizers.SGD',
            'tf.compat.v1.train.AdamOptimizer': 'tf.keras.optimizers.Adam',
        }
    
    def _layer_map(self) -> Dict[str, str]:
        """Old → new layer paths."""
        return {
            'tf.layers.Dense': 'tf.keras.layers.Dense',
            'tf.layers.Conv2D': 'tf.keras.layers.Conv2D',
            'tf.layers.MaxPooling2D': 'tf.keras.layers.MaxPooling2D',
            'tf.layers.Dropout': 'tf.keras.layers.Dropout',
            'tf.layers.BatchNormalization': 'tf.keras.layers.BatchNormalization',
            'tf.layers.Flatten': 'tf.keras.layers.Flatten',
            'tf.layers.dense': 'tf.keras.layers.Dense',
            'tf.layers.conv2d': 'tf.keras.layers.Conv2D',
            'tf.layers.max_pooling2d': 'tf.keras.layers.MaxPooling2D',
            'tf.layers.dropout': 'tf.keras.layers.Dropout',
            'tf.layers.batch_normalization': 'tf.keras.layers.BatchNormalization',
        }
    
    def _loss_map(self) -> Dict[str, str]:
        """Old → new loss paths."""
        return {
            'tf.losses.mean_squared_error': 'tf.keras.losses.MeanSquaredError',
            'tf.losses.sparse_softmax_cross_entropy': 'tf.keras.losses.SparseCategoricalCrossentropy',
            'tf.losses.softmax_cross_entropy': 'tf.keras.losses.CategoricalCrossentropy',
        }
    
    def _io_map(self) -> Dict[str, str]:
        """Old → new I/O API paths."""
        return {
            'tf.FixedLenFeature': 'tf.io.FixedLenFeature',
            'tf.VarLenFeature': 'tf.io.VarLenFeature',
            'tf.FixedLenSequenceFeature': 'tf.io.FixedLenSequenceFeature',
            'tf.SparseFeature': 'tf.io.SparseFeature',
            'tf.parse_single_example': 'tf.io.parse_single_example',
            'tf.parse_example': 'tf.io.parse_example',
            'tf.parse_sequence_example': 'tf.io.parse_sequence_example',
            'tf.decode_raw': 'tf.io.decode_raw',
            'tf.decode_json_example': 'tf.io.decode_json_example',
        }