! Call the actual Fortran UMAT symbol with Abaqus argument order and array layout.
program test_umat_wrapper
    use, intrinsic :: iso_c_binding, only: c_double, c_int
    implicit none
    real(c_double) :: stress(6), state(23), stiffness(6,6), sse, spd, scd, rpl
    real(c_double) :: ddsddt(6), drplde(6), drpldt, stran(6), dstran(6)
    real(c_double) :: time(2), dtime, temp, dtemp, predef(1), dpred(1)
    real(c_double) :: props(16), coords(3), drot(3,3), pnewdt, celent
    real(c_double) :: dfgrd0(3,3), dfgrd1(3,3)
    integer(c_int) :: step(4), kinc
    character(len=80) :: name

    props = [0.0d0, 300.0d0, 10.0d0, 3.0d0, 1.0d-5, 1.0d0, 0.0d0, 1.0d0, 1.0d0, &
             10.0d0, 3.0d0, 1.0d-5, 1.0d0, 0.0d0, 1.0d0, 1.0d0]
    name = 'FORTRAN_ABI_TEST'
    step = [1_c_int, 1_c_int, 0_c_int, 0_c_int]
    time = 0
    temp = 300
    dtemp = 7
    dtime = 0.5d0
    state = 0
    stran = 0
    dstran = [0.0d0, 0.0d0, 0.0d0, 0.002d0, 0.003d0, -0.004d0]
    pnewdt = 10
    stress = 8
    stiffness = -1
    ddsddt = -1
    sse = -1
    spd = -1
    scd = -1
    rpl = -1
    drplde = -1
    drpldt = -1
    predef = 0
    dpred = 0
    coords = 0
    drot = 0
    celent = 1
    dfgrd0 = 0
    dfgrd1 = 0

    kinc = 0
    call invoke()
    if (maxval(abs(stress-8.0d0)) > 0 .or. maxval(abs(state)) > 0 .or. sse /= -1) stop 1
    if (abs(stiffness(4,4)-3.0d0) > 1.0d-12) stop 2

    kinc = 1
    call invoke()
    if (maxval(abs(stress(4:6)-3.0d0*dstran(4:6))) > 1.0d-12) stop 3
    if (maxval(abs(stress(1:3)+.0021d0)) > 1.0d-12) stop 4
    if (maxval(abs(ddsddt(1:3)+.0003d0)) > 1.0d-12) stop 5
    if (pnewdt /= 10 .or. scd /= 0 .or. spd /= 0 .or. sse <= 0 .or. rpl /= 0) stop 6
    if (state(22) /= 0 .or. abs(state(23)-sse) > 1.0d-12) stop 7

    step(4) = 1
    stress = 7
    call invoke()
    if (maxval(abs(stress-7.0d0)) > 0) stop 8
    print *, 'Fortran UMAT ABI, stiffness query, thermal and shear update passed.'
contains
    subroutine invoke()
        call umat(stress, state, stiffness, sse, spd, scd, rpl, ddsddt, drplde, drpldt, &
                  stran, dstran, time, dtime, temp, dtemp, predef, dpred, name, &
                  3_c_int, 3_c_int, 6_c_int, 23_c_int, props, 16_c_int, coords, drot, &
                  pnewdt, celent, dfgrd0, dfgrd1, 1_c_int, 1_c_int, 1_c_int, 1_c_int, step, kinc)
    end subroutine invoke
end program test_umat_wrapper
