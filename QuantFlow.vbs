' QuantFlow Systems - Desktop Launcher (project venv, zero console window)
' Pure ASCII content only (VBS + Windows cmd GBK safety)
Set WshShell = CreateObject("WScript.Shell")
Set Fso = CreateObject("Scripting.FileSystemObject")
strPythonw = "D:\ML_Projects\.venv\Scripts\pythonw.exe"
strScript = "D:\ML_Projects\quant-platform\desktop_app.py"
If Fso.FileExists(strPythonw) Then
    WshShell.CurrentDirectory = "D:\ML_Projects\quant-platform"
    WshShell.Run """" & strPythonw & """ """ & strScript & """", 0, False
Else
    MsgBox "Missing project venv: " & strPythonw & vbCrLf & vbCrLf & _
           "Please check D:\ML_Projects\.venv installation.", 16, "QuantFlow"
End If
Set Fso = Nothing
Set WshShell = Nothing
