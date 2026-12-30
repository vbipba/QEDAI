"""
Lean 4 Language Server Protocol (LSP) Client Interface

Establishes bidirectional JSON-RPC communication with `lake env lean --server` to
provide real-time, interactive environment diagnostics during statement design.
"""

import os
import sys
import json
import asyncio
import logging
from typing import Dict, List, Optional, Any

class LeanLspClient:
    """Manages the lifecycle of a Lean 4 LSP Server subprocess and queries diagnostics"""

    def __init__(self, lean_executable: str = "lean", workspace_dir: Optional[str] = None):
        """
        Initialize the LSP client.
        
        Args:
            lean_executable: Path or command name for the Lean executable
            workspace_dir: Path to the Lean project workspace
        """
        self.lean_executable = lean_executable
        self.workspace_dir = workspace_dir or os.getcwd()
        self.logger = logging.getLogger(__name__)
        self.process: Optional[asyncio.subprocess.Process] = None
        self.request_id = 0
        self._reader_task: Optional[asyncio.Task] = None
        self.diagnostics: Dict[str, List[Dict[str, Any]]] = {}

    async def start(self) -> bool:
        """Start the Lean 4 LSP server process"""
        try:
            self.logger.info(f"Starting Lean LSP server: lake env {self.lean_executable} --server in {self.workspace_dir}")
            
            # Using lake env ensures Mathlib is in scope
            cmd = ["lake", "env", self.lean_executable, "--server"]
            
            self.process = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.workspace_dir
            )
            
            # Start background reader task
            self._reader_task = asyncio.create_task(self._read_loop())
            
            # Send LSP initialize request
            await self._send_initialize()
            self.logger.info("Lean LSP server initialized successfully.")
            return True
            
        except FileNotFoundError:
            self.logger.warning("Lean or lake executable not found in path. LSP checks will be skipped.")
            return False
        except Exception as e:
            self.logger.error(f"Failed to start Lean LSP server: {e}")
            return False

    async def stop(self):
        """Terminate the LSP subprocess"""
        if self._reader_task:
            self._reader_task.cancel()
        if self.process:
            try:
                self.process.terminate()
                await self.process.wait()
            except Exception:
                pass
            self.process = None
        self.logger.info("Lean LSP server stopped.")

    async def check_file(self, uri: str, code: str) -> List[Dict[str, Any]]:
        """
        Simulate opening a file buffer and retrieve active compiler diagnostics.
        
        Args:
            uri: Virtual file path identifier (e.g. file:///tmp/test.lean)
            code: Lean 4 proof code block to verify
            
        Returns:
            List of diagnostic dictionary errors/warnings
        """
        if not self.process:
            self.logger.warning("LSP process is not active; skipping compile diagnostics check.")
            return []
            
        self.diagnostics[uri] = []
        
        # 1. Send textDocument/didOpen
        await self._send_notification("textDocument/didOpen", {
            "textDocument": {
                "uri": uri,
                "languageId": "lean",
                "version": 1,
                "text": code
            }
        })
        
        # Allow time for server compilation and compilation diagnostics publish
        await asyncio.sleep(1.0)
        
        # 2. Return gathered diagnostics
        results = self.diagnostics.get(uri, [])
        
        # 3. Clean up by closing the text document
        await self._send_notification("textDocument/didClose", {
            "textDocument": {
                "uri": uri
            }
        })
        
        return results

    async def _send_initialize(self):
        """Send LSP initialization request"""
        self.request_id += 1
        await self._write_message({
            "jsonrpc": "2.0",
            "id": self.request_id,
            "method": "initialize",
            "params": {
                "processId": os.getpid(),
                "rootUri": f"file://{self.workspace_dir}",
                "capabilities": {}
            }
        })
        
        # Send initialized notification
        await self._send_notification("initialized", {})

    async def _send_notification(self, method: str, params: Dict[str, Any]):
        """Send a standard LSP notification message"""
        await self._write_message({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        })

    async def _write_message(self, msg: Dict[str, Any]):
        """Write JSON-RPC message to process stdin"""
        if not self.process or not self.process.stdin:
            return
            
        body = json.dumps(msg)
        content_length = len(body.encode('utf-8'))
        payload = f"Content-Length: {content_length}\r\n\r\n{body}"
        
        self.process.stdin.write(payload.encode('utf-8'))
        await self.process.stdin.drain()

    async def _read_loop(self):
        """Background loop reading JSON-RPC responses from stdout"""
        if not self.process or not self.process.stdout:
            return
            
        try:
            while True:
                line = await self.process.stdout.readline()
                if not line:
                    break
                    
                line_str = line.decode('utf-8').strip()
                if line_str.startswith("Content-Length:"):
                    length = int(line_str.split(":")[1].strip())
                    
                    # Consume delimiter \r\n
                    await self.process.stdout.readline()
                    
                    # Read message body
                    body = await self.process.stdout.readexactly(length)
                    msg = json.loads(body.decode('utf-8'))
                    
                    # Process message
                    self._process_message(msg)
                    
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self.logger.error(f"Error reading from Lean LSP stdout: {e}")

    def _process_message(self, msg: Dict[str, Any]):
        """Parse LSP diagnostics notifications"""
        method = msg.get("method")
        if method == "textDocument/publishDiagnostics":
            params = msg.get("params", {})
            uri = params.get("uri")
            diagnostics = params.get("diagnostics", [])
            self.diagnostics[uri] = diagnostics
            self.logger.debug(f"Received {len(diagnostics)} diagnostics for {uri}")
