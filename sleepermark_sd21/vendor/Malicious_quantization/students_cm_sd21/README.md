# Students on the channel-matched-carrier SD2.1 teacher (separate copy)

Copy of `radioactive_students` with an extra verifier `cm` (frozen SD2.1 Structure32 reader + channel-matched carrier,
pilot 6, beta = 3). Running copy on .21: `/var/lib/structure32_inference_broyden/students_pkg`
(work dir `/var/lib/structure32_inference_broyden/students_cm`, data linked to `teacher_cm_b3_s5_m25`).

    VERIFIER=cm STUDENTS=janus MODES=r4 WORK=<work> GPU=0 USE_CURRENT_PYTHON=1 PY_BIN=/var/lib/vllm/env/bin/python bash run.sh

`radioactive_students/` (the committed SD3.5 flows) is unchanged.
