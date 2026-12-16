#pragma once
// Common N16R8 dual USB-C CAM wiring. Confirm against the PCB revision.
namespace pins {
constexpr int sdClk=39, sdCmd=38, sdD0=40;
constexpr int sda=4, scl=5, vsync=6, href=7, xclk=15, pclk=13;
constexpr int d0=11, d1=9, d2=8, d3=10, d4=12, d5=18, d6=17, d7=16;
constexpr int pwdn=-1, reset=-1;
constexpr bool flipVertical=true, mirror=false;
}
