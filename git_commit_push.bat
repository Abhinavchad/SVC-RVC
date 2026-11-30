@echo off
rem Commit the new code on a branch and push it to GitHub. Output also in git_push_log.txt
cd /d "%~dp0"
(
git checkout -b experiments-and-release
git add -A
git status --short
git commit -F commit_msg.txt
git push -u origin experiments-and-release
git log --oneline -3
) > git_push_log.txt 2>&1
type git_push_log.txt
pause
